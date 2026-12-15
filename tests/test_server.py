import asyncio

import pytest

from mlserver import MLServer
from mlserver.settings import Settings


async def test_server_start_is_single_flight(mocker, prometheus_registry):
    server = MLServer(Settings())
    transports_started = asyncio.Event()
    transports_released = asyncio.Event()
    started_count = 0
    transport_count = 2 + int(server._metrics_server is not None)

    async def transport():
        nonlocal started_count
        started_count += 1
        if started_count == transport_count:
            transports_started.set()
        await transports_released.wait()

    async def stop_transport(*args, **kwargs):
        transports_released.set()

    for transport_server in (
        server._rest_server,
        server._grpc_server,
        server._metrics_server,
    ):
        if transport_server is not None:
            mocker.patch.object(transport_server, "start", new=transport)
            mocker.patch.object(transport_server, "stop", new=stop_transport)

    startup_task = asyncio.create_task(server.start())
    await transports_started.wait()

    assert len(server._server_tasks) == transport_count
    assert not server._startup_model_tasks
    assert server._stop_task is None
    assert server._live

    await server.start()
    assert len(server._server_tasks) == transport_count
    assert not startup_task.done()

    await server.stop()
    await startup_task

    assert not server._server_tasks
    assert not server._startup_model_tasks
    assert server._stop_task is None
    assert not server._live


async def test_start_returns_while_shutdown_is_in_progress(mocker, prometheus_registry):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def stop_resources(_sig=None):
        cleanup_started.set()
        await release_cleanup.wait()

    mocker.patch.object(server, "_stop_resources", new=stop_resources)

    try:
        stop_task = asyncio.create_task(server.stop())
        await cleanup_started.wait()

        await server.start()
        assert not server._live
    finally:
        release_cleanup.set()
        await stop_task
        server._stop_resources = original_stop_resources
        await server.stop()


async def test_stop_cancels_server_tasks_when_resource_cleanup_fails(
    mocker, prometheus_registry
):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    task_started = asyncio.Event()

    async def server_task_body():
        task_started.set()
        await asyncio.Future()

    server_task = asyncio.create_task(server_task_body())
    server._server_tasks.append(server_task)
    await task_started.wait()

    async def failing_stop_resources(_sig=None):
        raise RuntimeError("resource cleanup failed")

    mocker.patch.object(server, "_stop_resources", new=failing_stop_resources)

    try:
        with pytest.raises(RuntimeError, match="resource cleanup failed") as failure:
            await server.stop()

        assert server_task.cancelled()
        assert server._stop_task is None
        assert server._stop_result.exception() is failure.value
    finally:
        server._stop_resources = original_stop_resources
        await server.stop()


async def test_stop_cancels_startup_model_tasks(mocker, prometheus_registry):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    task_started = asyncio.Event()

    async def model_task_body():
        task_started.set()
        await asyncio.Future()

    model_task = asyncio.create_task(model_task_body())
    server._startup_model_tasks.append(model_task)
    await task_started.wait()
    mocker.patch.object(server, "_stop_resources", new=mocker.AsyncMock())

    try:
        await server.stop()

        assert model_task.cancelled()
        assert server._stop_task is None
    finally:
        server._stop_resources = original_stop_resources
        await server.stop()


async def test_start_validation_failure_resets_live(mocker, prometheus_registry):
    server = MLServer(Settings())
    mocker.patch(
        "mlserver.server.log_runtime_security_mode",
        side_effect=RuntimeError("invalid trusted runtimes"),
    )

    try:
        with pytest.raises(RuntimeError, match="invalid trusted runtimes allowlist"):
            await server.start()

        assert not server._live
        assert server._stop_task is None
    finally:
        await server.stop()


async def test_server_propagates_model_operation_timeout(prometheus_registry):
    model_operation_timeout = 37
    server = MLServer(Settings(model_operation_timeout=model_operation_timeout))

    try:
        assert (
            server._model_registry._model_operation_timeout == model_operation_timeout
        )
        assert (
            server._model_repository_handlers._model_operation_timeout
            == model_operation_timeout
        )
    finally:
        await server.stop()


async def test_repeated_stop_does_not_start_duplicate_cleanup(
    mocker, prometheus_registry
):
    server = MLServer(Settings())
    original_stop_resources = server._stop_resources
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_calls = 0

    async def stop_resources(_sig=None):
        nonlocal cleanup_calls
        cleanup_calls += 1
        cleanup_started.set()
        await release_cleanup.wait()

    mocker.patch.object(server, "_stop_resources", new=stop_resources)

    try:
        first_stop = asyncio.create_task(server.stop())
        await cleanup_started.wait()
        await server.stop()

        assert cleanup_calls == 1
    finally:
        release_cleanup.set()
        await first_stop
        try:
            await server.stop()
            assert cleanup_calls == 1
        finally:
            server._stop_resources = original_stop_resources


async def test_completed_shutdown_does_not_repeat_expired_drain(
    mocker, prometheus_registry
):
    server = MLServer(Settings(shutdown_drain_timeout=0.01))
    admission = server._model_registry._admission

    async def blocked_drain():
        await asyncio.Event().wait()

    drain = mocker.patch.object(admission, "shutdown", side_effect=blocked_drain)
    close = mocker.patch.object(server, "_stop_resources")
    await asyncio.wait_for(server.stop(), 5)
    await asyncio.wait_for(server.stop(), 5)
    drain.assert_awaited_once()
    close.assert_awaited_once()


@pytest.mark.parametrize("cancel_start", [False, True])
@pytest.mark.parametrize(
    "load_result", ["success", "failure", "interrupted", "cancelled"]
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_start_joins_signal_shutdown_after_startup_settles(
    mocker,
    prometheus_registry,
    sum_model_settings,
    cancel_start,
    load_result,
    cleanup_fails,
):
    from mlserver.utils import defer_cancellation
    from mlserver.errors import ModelDraining

    server = MLServer(Settings(parallel_workers=0))
    loading, finish_load = asyncio.Event(), asyncio.Event()
    transports_done, closing, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    cleaned = asyncio.Event()
    error = ValueError("startup preparation failed")
    cleanup_error = RuntimeError("pool close failed")

    @defer_cancellation(timeout=5)
    async def load(_):
        loading.set()
        await finish_load.wait()
        if load_result == "failure":
            raise error
        if load_result == "cancelled":
            raise asyncio.CancelledError()
        if load_result == "interrupted":
            interrupted = ModelDraining(sum_model_settings.name)
            setattr(interrupted, "_interrupted", True)
            raise interrupted

    async def transport():
        await transports_done.wait()

    async def cleanup(_sig=None):
        transports_done.set()
        await asyncio.gather(*server._startup_model_tasks, return_exceptions=True)
        closing.set()
        await release.wait()
        cleaned.set()
        if cleanup_fails:
            raise cleanup_error

    mocker.patch.object(server._model_registry, "load", new=load)
    mocker.patch.object(server, "_stop_resources", new=cleanup)
    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component is not None:
            mocker.patch.object(component, "start", new=transport)
    start = asyncio.create_task(server.start([sum_model_settings]))
    stop = None
    try:
        await asyncio.wait_for(loading.wait(), 5)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(transports_done.wait(), 5)
        finish_load.set()
        await asyncio.wait_for(closing.wait(), 5)
        if cancel_start:
            start.cancel()
            await asyncio.sleep(0)
            start.cancel()
        done, _ = await asyncio.wait((start,), timeout=0.03)
        assert not done
        assert not stop.done()
        assert not cleaned.is_set()
        release.set()
        if load_result == "failure":
            with pytest.raises(ValueError) as failure:
                await asyncio.wait_for(start, 5)
            assert failure.value is error
        elif cancel_start:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(start, 5)
        elif cleanup_fails:
            with pytest.raises(RuntimeError) as failure:
                await asyncio.wait_for(start, 5)
            assert failure.value is cleanup_error
        else:
            await asyncio.wait_for(start, 5)
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failure:
                await asyncio.wait_for(stop, 5)
            assert failure.value is cleanup_error
            assert server._stop_result.exception() is cleanup_error
            assert not server._shutdown_complete
        else:
            await asyncio.wait_for(stop, 5)
        assert cleaned.is_set()
    finally:
        finish_load.set()
        transports_done.set()
        release.set()
        await asyncio.gather(
            *(task for task in (start, stop) if task is not None),
            return_exceptions=True,
        )


@pytest.mark.parametrize(
    ("depth", "genuine_failure", "base_group"),
    [
        (0, False, False),
        (1, False, False),
        (2, False, False),
        (1, True, False),
        (0, False, True),
        (0, True, True),
        (0, "fatal", True),
    ],
    ids=["direct", "grouped", "nested", "mixed", "base", "base-mixed", "base-fatal"],
)
@pytest.mark.parametrize("cancel_start", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_real_stop_classifies_delegated_preparation(
    monkeypatch,
    prometheus_registry,
    sum_model_settings,
    caplog,
    depth,
    genuine_failure,
    base_group,
    cancel_start,
    cleanup_fails,
):
    from unittest.mock import Mock

    from mlserver.errors import ModelDraining
    from mlserver.preparation import prepare_model

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    stopping, release_stop, transports_done = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    construct = Mock(return_value="native result")
    discard = Mock()
    genuine_error = (
        GeneratorExit("fatal hook failure")
        if genuine_failure == "fatal"
        else ValueError("genuine hook failure")
    )
    stop_error = RuntimeError("transport stop failed")
    stop_tasks = []
    transport_tasks = []
    load_tasks = []
    candidates = []

    async def transport():
        await transports_done.wait()

    async def stop_transport(_sig=None):
        stopping.set()
        await release_stop.wait()
        transports_done.set()
        if cleanup_fails:
            raise stop_error

    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "start", transport)
        monkeypatch.setattr(component, "stop", stop_transport)

    async def hook(model):
        candidates.append(model)
        load_tasks.extend(server._startup_model_tasks)
        transport_tasks.extend(server._server_tasks)
        # Real stop closes admission before the delegated child can enter
        # preparation. Cancellation and exception groups follow normal tasks.
        stop_tasks.append(asyncio.create_task(server.stop()))

        if base_group:
            # Hooks may explicitly aggregate cancellation, unlike TaskGroup,
            # which omits child CancelledError from its exception groups.
            try:
                await stopping.wait()
            finally:
                try:
                    await prepare_model(construct, model.settings, discard)
                except ModelDraining as interrupted:
                    failures: list[BaseException] = [
                        interrupted,
                        asyncio.CancelledError("cancelled child"),
                    ]
                    if genuine_failure:
                        failures.append(genuine_error)
                    raise BaseExceptionGroup("hook outcomes", failures)

        async def prepare():
            await stopping.wait()
            await prepare_model(construct, model.settings, discard)

        async def fail():
            await stopping.wait()
            raise genuine_error

        async def delegate(level):
            if level == 0:
                await prepare()
                return
            async with asyncio.TaskGroup() as group:
                group.create_task(delegate(level - 1))
                if genuine_failure:
                    group.create_task(fail())

        await delegate(depth)
        return model

    server._model_registry._on_model_load.insert(0, hook)
    start = asyncio.create_task(server.start([sum_model_settings]))
    try:
        await asyncio.wait_for(stopping.wait(), 5)
        await asyncio.wait_for(
            asyncio.gather(
                *(asyncio.shield(task) for task in load_tasks), return_exceptions=True
            ),
            5,
        )
        if cancel_start:
            start.cancel()
            await asyncio.sleep(0)
            start.cancel()
        assert not stop_tasks[0].done()
        assert not start.done()
        construct.assert_not_called()
        discard.assert_not_called()
        assert await server._model_registry.get_models() == []
        assert all(not model.ready for model in candidates)
        if not genuine_failure:
            assert not server._model_registry._load_failures
        release_stop.set()
        if genuine_failure:
            expected = BaseExceptionGroup if base_group else ExceptionGroup
            with pytest.raises(expected) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value.subgroup(type(genuine_error)) is not None
            assert "A failure occurred during server startup" in caplog.text
        elif cancel_start:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(start, 5)
        elif cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value is stop_error
        else:
            await asyncio.wait_for(start, 5)
        if not genuine_failure:
            assert "A failure occurred during server startup" not in caplog.text
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(stop_tasks[0], 5)
            assert failed.value is stop_error
            assert not server._shutdown_complete
        else:
            await asyncio.wait_for(stop_tasks[0], 5)
            assert server._shutdown_complete
    finally:
        release_stop.set()
        transports_done.set()
        transport_tasks.extend(server._server_tasks)
        if not stop_tasks:
            stop_tasks.append(asyncio.create_task(server.stop()))
        await asyncio.gather(
            start, *stop_tasks, *transport_tasks, return_exceptions=True
        )


@pytest.mark.parametrize(
    ("second_outcome", "failure_first"),
    [("failed", False), ("failed", True), ("interrupted", False), ("success", False)],
    ids=["late-failure", "early-failure", "both-interrupted", "sibling-success"],
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_start_checks_all_startup_load_outcomes(
    monkeypatch,
    prometheus_registry,
    sum_model_settings,
    caplog,
    second_outcome,
    failure_first,
    cleanup_fails,
):
    from mlserver.registry import _is_load_interrupted

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    entered = {name: asyncio.Event() for name in ("a", "b")}
    gates = {name: asyncio.Event() for name in ("a", "b")}
    stopping, release_stop, transports_done = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    genuine_error = ValueError("second model failed while unwinding")
    stop_error = RuntimeError("transport stop failed")
    models = [
        sum_model_settings.model_copy(update={"name": name}) for name in ("a", "b")
    ]

    async def transport():
        await transports_done.wait()

    async def stop_transport(_sig=None):
        stopping.set()
        await release_stop.wait()
        transports_done.set()
        if cleanup_fails:
            raise stop_error

    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "start", transport)
        monkeypatch.setattr(component, "stop", stop_transport)

    async def hook(model):
        entered[model.name].set()
        if model.name == "b" and second_outcome == "success":
            return model
        try:
            await asyncio.Future()
        finally:
            await gates[model.name].wait()
            if model.name == "b" and second_outcome == "failed":
                raise genuine_error

    server._model_registry._on_model_load.insert(0, hook)
    start = asyncio.create_task(server.start(models))
    stop = None
    transports = []
    try:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in entered.values())), 5
        )
        loads = tuple(server._startup_model_tasks)
        transports = tuple(server._server_tasks)
        if second_outcome == "success":
            await asyncio.wait_for(asyncio.shield(loads[1]), 5)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(stopping.wait(), 5)
        order = (1, 0) if failure_first else (0, 1)
        for index in order:
            gates[models[index].name].set()
            result = (
                await asyncio.wait_for(
                    asyncio.gather(
                        asyncio.shield(loads[index]), return_exceptions=True
                    ),
                    5,
                )
            )[0]
            if index == 1 and second_outcome == "failed":
                assert result is genuine_error
            elif index == 0 or second_outcome == "interrupted":
                assert _is_load_interrupted(result)
            assert not start.done()
        release_stop.set()
        if second_outcome == "failed":
            with pytest.raises(ValueError) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value is genuine_error
            assert "A failure occurred during server startup" in caplog.text
        elif cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(start, 5)
            assert failed.value is stop_error
        else:
            await asyncio.wait_for(start, 5)
        if cleanup_fails:
            with pytest.raises(RuntimeError) as failed:
                await asyncio.wait_for(stop, 5)
            assert failed.value is stop_error
        else:
            await asyncio.wait_for(stop, 5)
        assert server._shutdown_complete is not cleanup_fails
    finally:
        for gate in gates.values():
            gate.set()
        release_stop.set()
        transports_done.set()
        transports = (*transports, *server._server_tasks)
        if stop is None:
            stop = asyncio.create_task(server.stop())
        await asyncio.gather(
            start,
            stop,
            *transports,
            return_exceptions=True,
        )
        for model in await server._model_registry.get_models():
            await server._model_registry.unload(model.name)


@pytest.mark.parametrize("unload_outcome", ["cancelled", "failed", "successful"])
async def test_stop_distinguishes_child_cleanup_cancellation(
    monkeypatch, prometheus_registry, sum_model_settings, unload_outcome
):
    from unittest.mock import AsyncMock

    from mlserver.errors import ModelLoadError, ModelUnloadError
    from tests.fixtures import SumModel

    server = MLServer(Settings(parallel_workers=0, metrics_endpoint=None))
    for component in (server._rest_server, server._grpc_server):
        monkeypatch.setattr(component, "stop", AsyncMock())
    candidate = SumModel(sum_model_settings)
    cancelled = asyncio.CancelledError("runtime unload cancelled")
    failure = RuntimeError("runtime unload failed")

    async def reject(model):
        raise ValueError("load rejection triggers candidate cleanup")

    async def unload():
        if unload_outcome == "cancelled":
            raise cancelled
        if unload_outcome == "failed":
            raise failure
        return True

    server._model_registry._model_initialiser = lambda _: candidate
    server._model_registry._on_model_load.insert(0, reject)
    monkeypatch.setattr(candidate, "unload", unload)
    admission = server._model_registry._admission
    waited = AsyncMock(wraps=admission.wait_for_cleanup)
    monkeypatch.setattr(admission, "wait_for_cleanup", waited)
    try:
        with pytest.raises((ValueError, ModelLoadError)):
            await server._model_registry.load(sum_model_settings)
        # shutdown() performs the initial drain; the second call is the
        # separate inference-cleanup wait after resource shutdown.
        if unload_outcome == "cancelled":
            with pytest.raises(ModelUnloadError) as stopped:
                await asyncio.wait_for(server.stop(), 5)
            assert isinstance(stopped.value.__cause__, asyncio.CancelledError)
        elif unload_outcome == "failed":
            with pytest.raises(RuntimeError) as stopped:
                await asyncio.wait_for(server.stop(), 5)
            assert stopped.value is failure
        else:
            await asyncio.wait_for(server.stop(), 5)
        assert waited.await_count == 2
        assert server._shutdown_complete is (unload_outcome == "successful")
    finally:
        monkeypatch.setattr(candidate, "unload", AsyncMock(return_value=True))
        if candidate.name in server._model_registry._models:
            await server._model_registry.unload(candidate.name)
        await server.stop()


async def test_shutdown_join_cannot_await_itself(prometheus_registry):
    server = MLServer(Settings(parallel_workers=0))
    server._stop_task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    server._stop_result = loop.create_future()
    settle_owner = loop.call_soon(server._stop_result.set_result, None)
    try:
        await server._wait_for_shutdown()
        assert not server._stop_result.done(), "shutdown attempted to join itself"
    finally:
        settle_owner.cancel()
        server._stop_result.cancel()
        server._stop_task = None
        await server.stop()


@pytest.mark.parametrize("expire", [False, True])
async def test_shutdown_owns_retained_cleanup_after_transports_stop(
    mocker, prometheus_registry, sum_model_settings, expire
):
    from mlserver.inference_lifetime import own_inference_task

    server = MLServer(
        Settings(
            parallel_workers=0,
            shutdown_drain_timeout=0.01,
            shutdown_cleanup_timeout=0.05 if expire else 5,
        )
    )
    transports_done, closing, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def transport():
        await transports_done.wait()

    async def stop_resources(_sig=None):
        transports_done.set()

    async def cleanup():
        closing.set()
        await release.wait()

    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component is not None:
            mocker.patch.object(component, "start", new=transport)
    mocker.patch.object(server, "_stop_resources", new=stop_resources)
    model = await server._model_registry.load(sum_model_settings)
    admission = server._model_registry._admission
    with admission.accept(model, model.name):
        owned = asyncio.create_task(cleanup())
        own_inference_task(owned)
    start = asyncio.create_task(server.start())
    stop = None
    try:
        await asyncio.wait_for(closing.wait(), 5)
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                await asyncio.sleep(0)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(transports_done.wait(), 5)
        assert not start.done() and not stop.done()
        done, _ = await asyncio.wait((start, stop), timeout=0.02)
        assert not done, "shutdown returned while retained cleanup was blocked"
        assert admission.has_pending
        if expire:
            results = await asyncio.wait_for(
                asyncio.gather(start, stop, return_exceptions=True), 5
            )
            assert all(isinstance(error, TimeoutError) for error in results)
            assert all("shutdown_cleanup_timeout" in str(error) for error in results)
            assert not owned.done(), "cleanup expiry must not pretend work settled"
            assert not server._shutdown_complete
            assert server._stop_result.exception() is results[1]
        else:
            release.set()
            await asyncio.wait_for(asyncio.gather(start, stop), 5)
            assert owned.done()
            assert not admission.has_pending
            assert server._shutdown_complete
    finally:
        release.set()
        await asyncio.gather(
            *(task for task in (owned, start, stop) if task is not None),
            return_exceptions=True,
        )
        await server.stop()
        await server._model_registry.unload(model.name)


async def test_start_reports_cancelled_signal_shutdown(mocker, prometheus_registry):
    server = MLServer(Settings(parallel_workers=0))
    transports_done, closing, release = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def transport():
        await transports_done.wait()

    async def cleanup(_sig=None):
        transports_done.set()
        closing.set()
        await release.wait()

    for component in (server._rest_server, server._grpc_server, server._metrics_server):
        if component is not None:
            mocker.patch.object(component, "start", new=transport)
    mocker.patch.object(server, "_stop_resources", new=cleanup)
    start = asyncio.create_task(server.start())
    stop = None
    try:
        async with asyncio.timeout(5):
            while not server._data_plane.is_startup_complete:
                await asyncio.sleep(0)
        stop = asyncio.create_task(server.stop())
        await asyncio.wait_for(closing.wait(), 5)
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop, 5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(start, 5)
    finally:
        release.set()
        transports_done.set()
        await asyncio.gather(
            *(task for task in (start, stop) if task is not None),
            return_exceptions=True,
        )
        await server.stop()
