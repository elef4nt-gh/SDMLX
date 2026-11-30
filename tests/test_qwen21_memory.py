"""Qwen ownership/budget checks and tiny CPU VAE entry fixtures; no full weights."""
from types import SimpleNamespace
import unittest
import weakref
from unittest import mock

import mlx.core as mx

from .. import nodes, qwen21_nodes
from ..qwen21_native import reference_cache, residency, runtime


GIB = 1024**3
KINDS = ('unet', 'clip', 'vision')


class Model:
    def parameters(self):
        return {}


class FakePool:
    """Model only the documented allocator control API, never real MLX memory."""
    def __init__(self):
        self.limit = 8*GIB
        self.cached = 0
        self.events = []

    def set_limit(self, value):
        previous = self.limit
        self.limit = value
        self.events.append(('limit', value))
        return previous

    def get_cached(self):
        self.events.append(('size', self.cached))
        return self.cached

    def synchronize(self):
        self.events.append(('synchronize',))

    def clear(self):
        self.events.append(('clear',))
        self.cached = 0


class QwenMemoryTests(unittest.TestCase):
    def setUp(self):
        # Do not call residency.clear() before mocks: it can synchronize Metal.
        # Restore the original ownership dictionaries after each isolated test.
        self.pool = FakePool()
        patches = {
            'set_limit': mock.patch.object(mx, 'set_cache_limit', side_effect=self.pool.set_limit),
            'get_cached': mock.patch.object(mx, 'get_cache_memory', side_effect=self.pool.get_cached),
            'synchronize': mock.patch.object(mx, 'synchronize', side_effect=self.pool.synchronize),
            'clear_pool': mock.patch.object(mx, 'clear_cache', side_effect=self.pool.clear),
        }
        for name, patch in patches.items():
            setattr(self, name, patch.start())
            self.addCleanup(patch.stop)
        for patch in (
                mock.patch.dict(residency._MODELS, {kind: None for kind in KINDS}, clear=True),
                mock.patch.dict(nodes.MEMORY_CACHE_POLICY, {'mode': 'balanced'}),
                mock.patch.dict(reference_cache._entries, {}, clear=True),
                mock.patch.object(reference_cache, '_bytes', 0),
                mock.patch.object(reference_cache, '_generation', 0)):
            patch.start()
            self.addCleanup(patch.stop)

    def remember_without_caller_reference(self, kind, finalized):
        model = Model()
        reference = weakref.ref(model)
        weakref.finalize(model, finalized.append, kind)
        residency.get(kind, ('old',), lambda: model)
        return reference

    def test_replaced_model_is_finalized_before_synchronization_and_new_factory(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                finalized, events = [], []
                old = self.remember_without_caller_reference(kind, finalized)
                self.assertIsNotNone(old())

                def synchronized():
                    events.append('synchronize')
                    self.assertIsNone(old(), 'Old resident still owns its weights at the synchronization boundary.')
                    self.assertEqual(finalized, [kind])

                def factory():
                    events.append('factory')
                    self.assertIsNone(old(), 'Old resident overlaps replacement allocation.')
                    self.assertEqual(finalized, [kind])
                    self.assertIsNone(residency._MODELS[kind])
                    return Model()

                self.synchronize.side_effect = synchronized
                replacement, hit = residency.get(kind, ('new',), factory)
                self.assertFalse(hit)
                self.assertIs(residency._MODELS[kind][1], replacement)
                self.assertEqual(events, ['synchronize', 'factory'])
                residency._MODELS[kind] = None

    def test_warm_hit_keeps_model_and_does_not_call_factory_or_flush(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                finalized = []
                original = self.remember_without_caller_reference(kind, finalized)
                factory = mock.Mock(side_effect=AssertionError('Warm model was loaded again.'))
                model, hit = residency.get(kind, ('old',), factory)
                self.assertTrue(hit)
                self.assertIs(model, original())
                factory.assert_not_called()
                self.synchronize.assert_not_called()
                self.clear_pool.assert_not_called()
                del model
                self.assertIs(residency._MODELS[kind][1], original())
                self.assertEqual(finalized, [])
                residency._MODELS[kind] = None
                self.assertIsNone(original())

    def test_failed_replacement_frees_old_model_and_leaves_slot_empty(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                finalized = []
                old = self.remember_without_caller_reference(kind, finalized)

                def factory():
                    self.assertIsNone(old())
                    self.assertEqual(finalized, [kind])
                    self.assertIsNone(residency._MODELS[kind])
                    raise RuntimeError('replacement unavailable')

                with self.assertRaisesRegex(RuntimeError, 'replacement unavailable'):
                    residency.get(kind, ('new',), factory)
                self.assertIsNone(old())
                self.assertIsNone(residency._MODELS[kind])

    def test_replacement_does_not_invalidate_an_external_model_reference(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                external, _ = residency.get(kind, ('old',), Model)
                old = weakref.ref(external)
                finalized = []
                weakref.finalize(external, finalized.append, kind)

                def factory():
                    self.assertIs(old(), external)
                    self.assertIsNone(residency._MODELS[kind])
                    return Model()

                replacement, hit = residency.get(kind, ('new',), factory)
                self.assertFalse(hit)
                self.assertIsNot(replacement, external)
                self.assertEqual(external.parameters(), {})
                self.assertEqual(finalized, [])
                del external
                self.assertIsNone(old())
                self.assertEqual(finalized, [kind])
                residency._MODELS[kind] = None

    def test_managed_modes_bound_unused_pool_and_restore_previous_limit(self):
        for mode in ('balanced', 'keep_warm', 'low_memory'):
            with self.subTest(mode=mode):
                nodes.MEMORY_CACHE_POLICY['mode'] = mode
                self.pool.limit = 8*GIB
                self.pool.cached = 4*GIB

                @residency.serialized
                def operation():
                    self.assertEqual(self.pool.limit, 4*GIB)
                    self.assertEqual(self.pool.cached, 4*GIB)
                    return 'complete'

                self.assertEqual(operation(), 'complete')
                self.assertEqual(self.pool.limit, 8*GIB)
                self.synchronize.assert_not_called()
                self.clear_pool.assert_not_called()

    def test_manual_and_off_leave_allocator_untouched_even_if_pool_is_large(self):
        for mode in ('manual', 'off'):
            with self.subTest(mode=mode):
                if mode == 'off':
                    with mock.patch.object(nodes, 'configure_mlx_memory_limits'):
                        nodes.set_memory_assist('off')
                    self.assertEqual(nodes.MEMORY_CACHE_POLICY['mode'], 'manual')
                else:
                    nodes.MEMORY_CACHE_POLICY['mode'] = mode
                self.pool.cached = 6*GIB

                @residency.serialized
                def operation():
                    self.assertEqual((self.pool.limit, self.pool.cached), (8*GIB, 6*GIB))

                operation()
                self.set_limit.assert_not_called()
                self.get_cached.assert_not_called()
                self.synchronize.assert_not_called()
                self.clear_pool.assert_not_called()

    def test_smaller_limits_including_zero_remain_effective_and_are_restored(self):
        for previous in (2*GIB, GIB//4, 0):
            for cached in (0, previous+1):
                with self.subTest(previous=previous, cached=cached):
                    self.pool.limit, self.pool.cached = previous, cached
                    self.pool.events.clear()

                    @residency.serialized
                    def operation():
                        self.assertEqual(self.pool.limit, previous)
                        self.assertEqual(self.pool.cached, 0)

                    operation()
                    self.assertEqual(self.pool.limit, previous)
                    actions = [event[0] for event in self.pool.events]
                    self.assertEqual(actions.count('clear'), int(cached > previous))
                    if cached > previous:
                        self.assertLess(actions.index('synchronize'), actions.index('clear'))

    def test_existing_oversized_pool_is_trimmed_before_body_without_dropping_residents_or_references(self):
        models = {kind: Model() for kind in KINDS}
        for kind, model in models.items():
            residency._MODELS[kind] = (('resident',), model)
        reference = object()
        reference_cache._entries['preserved-reference'] = (reference,)
        reference_cache._bytes = 17
        before_reference = reference_cache.info()
        self.pool.cached = 6*GIB

        @residency.serialized
        def operation():
            self.assertEqual(self.pool.limit, 4*GIB)
            self.assertEqual(self.pool.cached, 0)
            actions = [event[0] for event in self.pool.events]
            self.assertLess(actions.index('synchronize'), actions.index('clear'))
            self.assertEqual(actions.count('clear'), 1)
            for kind, model in models.items():
                self.assertIs(residency._MODELS[kind][1], model)
            self.assertIs(reference_cache._entries['preserved-reference'][0], reference)

        operation()
        self.assertEqual(self.pool.limit, 8*GIB)
        self.assertEqual(reference_cache.info(), before_reference)
        for kind, model in models.items():
            self.assertIs(residency._MODELS[kind][1], model)
        self.assertIs(reference_cache._entries['preserved-reference'][0], reference)

    def test_nested_calls_restore_inner_and_outer_limits_on_success_and_error(self):
        for failure in (None, 'inner', 'outer'):
            with self.subTest(failure=failure):
                self.pool.limit, self.pool.cached = 8*GIB, 0

                @residency.serialized
                def inner():
                    self.assertEqual(self.pool.limit, 4*GIB)
                    if failure == 'inner':
                        raise RuntimeError('inner failure')

                @residency.serialized
                def outer():
                    self.assertEqual(self.pool.limit, 4*GIB)
                    if failure == 'inner':
                        with self.assertRaisesRegex(RuntimeError, 'inner failure'):
                            inner()
                    else:
                        inner()
                    self.assertEqual(self.pool.limit, 4*GIB)
                    if failure == 'outer':
                        raise RuntimeError('outer failure')

                if failure == 'outer':
                    with self.assertRaisesRegex(RuntimeError, 'outer failure'):
                        outer()
                else:
                    outer()
                self.assertEqual(self.pool.limit, 8*GIB)

    def test_entry_trim_failures_restore_limit_and_never_enter_body(self):
        for failing_api in ('get_cached', 'synchronize', 'clear_pool'):
            with self.subTest(api=failing_api):
                self.pool.limit, self.pool.cached = 8*GIB, 6*GIB
                body = mock.Mock()
                operation = residency.serialized(body)
                api = getattr(self, failing_api)
                previous_side_effect = api.side_effect
                try:
                    api.side_effect = RuntimeError('entry trim failed')
                    with self.assertRaisesRegex(RuntimeError, 'entry trim failed'):
                        operation()
                    self.assertEqual(self.pool.limit, 8*GIB)
                    body.assert_not_called()
                finally:
                    api.side_effect = previous_side_effect

    def test_buffered_preserves_residents_and_reference_cache_on_success_and_failure(self):
        models = {kind: Model() for kind in KINDS}
        interrupt = lambda: None
        for kind, model in models.items():
            model._interrupt = interrupt
            residency._MODELS[kind] = (('resident',), model)
        reference = object()
        reference_cache._entries['preserved-reference'] = (reference,)
        reference_cache._bytes = 17
        before_reference = reference_cache.info()
        for fail in (False, True):
            with self.subTest(fail=fail):
                self.pool.limit, self.pool.cached = 8*GIB, 6*GIB

                @residency.buffered
                def vae_operation():
                    self.assertEqual(self.pool.limit, 4*GIB)
                    self.assertEqual(self.pool.cached, 0)
                    if fail:
                        raise RuntimeError('VAE operation failed')
                    return 'complete'

                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'VAE operation failed'):
                        vae_operation()
                else:
                    self.assertEqual(vae_operation(), 'complete')
                self.assertEqual(self.pool.limit, 8*GIB)
                for kind, model in models.items():
                    self.assertIs(residency._MODELS[kind][1], model)
                    self.assertIs(model._interrupt, interrupt)
                self.assertEqual(reference_cache.info(), before_reference)
                self.assertIs(reference_cache._entries['preserved-reference'][0], reference)

    def test_public_vae_encode_and_decode_use_budget_and_keep_resident_models(self):
        import torch
        from ..qwen21_native.native.model.qwen21_vae import qwen21_vae

        owner = self
        calls = []

        class VAE:
            post_quant_conv = SimpleNamespace(conv=SimpleNamespace(
                weight=SimpleNamespace(dtype=mx.float32)))

            def encode(self, pixels):
                owner.assertEqual(owner.pool.limit, 4*GIB)
                owner.assertEqual(pixels.shape, (1, 4, 16, 16))
                calls.append('encode')
                return mx.zeros((1, 64, 1, 1))

            def decode(self, latents):
                owner.assertEqual(owner.pool.limit, 4*GIB)
                owner.assertEqual(latents.shape, (1, 64, 1, 1))
                calls.append('decode')
                return mx.zeros((1, 4, 16, 16))

        models = {kind: Model() for kind in KINDS}
        for kind, model in models.items():
            residency._MODELS[kind] = (('resident',), model)
        handle = {'type': 'qwen21', 'component': 'vae', 'source': '/fixture/vae'}
        with mock.patch.object(qwen21_vae, 'Qwen21VAE', return_value=VAE()), \
             mock.patch.object(runtime, 'load_component', side_effect=lambda root, kind, model, interrupt: model), \
             mock.patch.object(runtime, 'release_memory'), \
             mock.patch.object(qwen21_nodes.comfy.model_management, 'unload_all_models'), \
             mock.patch.object(qwen21_nodes.comfy.model_management, 'throw_exception_if_processing_interrupted'):
            for encode in (True, False):
                self.pool.limit, self.pool.cached = 8*GIB, 6*GIB
                value = (torch.ones((1, 16, 16, 3)) if encode else
                         {'samples': torch.ones((1, 64, 1, 1)), 'model_family': 'qwen21'})
                result = qwen21_nodes.vae_execute(handle, value, encode=encode)
                self.assertEqual(self.pool.limit, 8*GIB)
                self.assertEqual(self.pool.cached, 0)
                if encode:
                    self.assertTrue(torch.equal(result['samples'], torch.zeros((1, 64, 1, 1))))
                else:
                    self.assertTrue(torch.equal(result, torch.full((1, 16, 16, 4), .5)))
                for kind, model in models.items():
                    self.assertIs(residency._MODELS[kind][1], model)
        self.assertEqual(calls, ['encode', 'decode'])


if __name__ == '__main__':
    unittest.main()
