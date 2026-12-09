import asyncio
import signal
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import iscoroutinefunction
from typing import cast
from weakref import ref

import anyio
import uvicorn
from fastapi.routing import APIRoute
from starlette.types import ASGIApp, Receive, Scope, Send

from ..settings import Settings
from ..handlers import DataPlane, ModelRepositoryHandlers, get_custom_handlers
from ..model import MLModel
from ..inference_lifetime import observe_inference_admission
from ..registry import ModelLoadOwner, model_load_owner

from .app import create_app
from .logging import (
    logger,
    disable_health_access_logs,
    clear_uvicorn_access_log_filters,
)


class _NoSignalServer(uvicorn.Server):
    def install_signal_handlers(self):
        pass


class _CustomRequestCancellation:
    """Respect framework thread shields and cancel an async model method once."""

    def __init__(self) -> None:
        self.scope = anyio.CancelScope()
        self.endpoint: asyncio.Task | None = None

    def cancel(self) -> None:
        if self.endpoint is None:
            self.scope.cancel()
        else:
            self.endpoint.cancel()


_custom_request: ContextVar[_CustomRequestCancellation] = ContextVar("custom_request")


def _async_custom_endpoint(method: Callable) -> Callable:
    @wraps(method)
    async def invoke(*args, **kwargs):
        request = _custom_request.get()
        request.endpoint = asyncio.current_task()
        try:
            return await method(*args, **kwargs)
        finally:
            request.endpoint = None

    return invoke


@dataclass(eq=False)
class _CustomRoutes:
    bound_model: MLModel
    owner: ModelLoadOwner
    routes: list[APIRoute]


class RESTServer:
    def __init__(
        self,
        settings: Settings,
        data_plane: DataPlane,
        model_repository_handlers: ModelRepositoryHandlers,
    ):
        self._settings = settings
        self._data_plane = data_plane
        self._model_repository_handlers = model_repository_handlers
        self._inference_waiters: set[asyncio.Task] = set()
        self._inference_handlers: set[asyncio.Future[None]] = set()
        self._custom_routes: set[_CustomRoutes] = set()
        self._app = create_app(
            self._settings,
            data_plane=self._data_plane,
            model_repository_handlers=self._model_repository_handlers,
            track_inference_response=self._track_inference_response,
        )

    async def add_custom_handlers(self, model: MLModel) -> MLModel:
        handlers = get_custom_handlers(model)
        if not handlers:
            return model
        owner = model_load_owner(model)
        start = len(self._app.routes)
        try:
            for custom_handler, handler_method in handlers:
                self._app.add_api_route(
                    custom_handler.rest_path,
                    handler_method,
                    methods=[custom_handler.rest_method],
                )
                route = cast(APIRoute, self._app.routes[-1])
                if iscoroutinefunction(handler_method):
                    # Preserve the bound endpoint used by route removal and the
                    # signature FastAPI already resolved for dependency injection.
                    route.dependant.call = _async_custom_endpoint(handler_method)
                route.app = self._track_inference_response(
                    self._track_custom_request(owner, route.app)
                )
        except Exception:
            # Registration is synchronous. Only this call appended these routes.
            del self._app.routes[start:]
            raise
        registration = _CustomRoutes(
            model, owner, cast(list[APIRoute], self._app.routes[start:])
        )
        self._custom_routes.add(registration)
        registered = ref(registration)

        def retire() -> None:
            installed = registered()
            if installed is not None:
                self._discard_custom_routes(installed)

        owner.retire_routes.append(retire)
        previous = model._on_load_failed

        def discard() -> None:
            # Routes call the instance directly, bypassing registry lookup.
            # Revoke them before waiting for abandoned native preparation;
            # retaining resource ownership must not retain serving eligibility.
            try:
                retire()
            finally:
                previous()

        model._on_load_failed = discard

        return model

    def _track_custom_request(self, owner: ModelLoadOwner, app: ASGIApp) -> ASGIApp:
        async def tracked(scope: Scope, receive: Receive, send: Send) -> None:
            admission = self._data_plane._model_registry._admission
            cancellation = _CustomRequestCancellation()
            token = _custom_request.set(cancellation)
            try:
                model = owner.model
                with cancellation.scope, admission.accept(
                    model, model.name, model.version
                ):
                    await app(scope, receive, send)
            finally:
                _custom_request.reset(token)

        return tracked

    def _track_inference_response(self, app: ASGIApp) -> ASGIApp:
        async def tracked(scope: Scope, receive: Receive, send: Send) -> None:
            waiter = asyncio.current_task()
            assert waiter is not None
            cancellation: _CustomRequestCancellation | None = None

            def admitted() -> None:
                nonlocal cancellation
                if waiter is not None:
                    cancellation = _custom_request.get(None)
                    self._inference_waiters.add(waiter)

            # Uvicorn waits for the ASGI task. Keep handler cleanup owned
            # separately so an expired inference response can let it exit.
            with observe_inference_admission(admitted):
                handler = asyncio.ensure_future(app(scope, receive, send))
            self._inference_handlers.add(handler)
            handler.add_done_callback(self._inference_handler_done)
            try:
                await asyncio.shield(handler)
            except asyncio.CancelledError:
                if cancellation is not None:
                    cancellation.cancel()
                else:
                    handler.cancel()
                raise
            finally:
                self._inference_waiters.discard(waiter)
                # Copied contexts may outlive this HTTP exchange.
                waiter = None
                cancellation = None

        return tracked

    def _inference_handler_done(self, handler: asyncio.Future[None]) -> None:
        self._inference_handlers.remove(handler)
        if not handler.cancelled():
            handler.exception()

    def cancel_inference_responses(self) -> None:
        # An inference handler can still own stream cleanup after its HTTP
        # waiter ends. Uvicorn can continue waiting for other HTTP routes.
        for waiter in self._inference_waiters:
            waiter.cancel()

    async def delete_custom_handlers(self, model: MLModel) -> MLModel:
        for registration in tuple(self._custom_routes):
            if registration.owner.model is model or registration.bound_model is model:
                self._discard_custom_routes(registration)
        return model

    def _discard_custom_routes(self, registration: _CustomRoutes) -> None:
        self._custom_routes.discard(registration)
        routes = {id(route) for route in registration.routes}
        self._app.routes[:] = [
            route for route in self._app.routes if id(route) not in routes
        ]
        registration.routes.clear()

    async def start(self):
        cfg = self._get_config()
        self._server = _NoSignalServer(cfg)
        if self._settings.access_log and not self._settings.debug:
            disable_health_access_logs()

        logger.info(
            "HTTP server running on "
            f"http://{self._settings.host}:{self._settings.http_port}"
        )

        await self._server.serve()

    def _get_config(self):
        kwargs = {}

        if self._settings._custom_rest_server_settings:
            logger.warning(
                "REST custom configuration is out of support. Use as your own risk"
            )
            kwargs.update(self._settings._custom_rest_server_settings)

        kwargs.update(
            {
                "host": self._settings.host,
                "port": self._settings.http_port,
                "root_path": self._settings.root_path,
                "access_log": self._settings.access_log,
            }
        )

        if self._settings.logging_settings:
            # If not None, use ours. Otherwise, let Uvicorn fall back on its
            # own config.
            kwargs.update({"log_config": self._settings.logging_settings})

        return uvicorn.Config(self._app, **kwargs)

    async def stop(self, sig: int | None = None):
        if sig is None:
            # `sig` is no longer optional for `handle_exit` in
            # latest `uvicorn`
            sig = signal.SIGINT

        self._server.handle_exit(sig=sig, frame=None)
        # handle_exit returns immediately; drain runs in serve().
        clear_uvicorn_access_log_filters()
