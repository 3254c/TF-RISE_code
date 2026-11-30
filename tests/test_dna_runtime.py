"""CPU/stdlib tests: no JAX import, device discovery or GPU use."""
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

POLICY = dict(TFRISE_DNA_RUNTIME_MODE='native', XLA_FLAGS='', JAX_PLATFORMS='cuda',
              JAX_ENABLE_X64='false', XLA_CLIENT_MEM_FRACTION='0.95',
              XLA_PYTHON_CLIENT_PREALLOCATE='true', JAX_ENABLE_COMPILATION_CACHE='true')


def fresh():
    source = Path(__file__).resolve().parents[1] / 'src/tfrise/dna_saliency/runtime.py'
    spec = importlib.util.spec_from_file_location('_tfrise_dna_runtime_test', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_jax(**changes):
    values = dict(jax_platforms='cuda', jax_enable_x64=False,
                  jax_enable_compilation_cache=True, jax_compilation_cache_dir=None,
                  jax_default_matmul_precision=None)
    values.update(changes)
    return SimpleNamespace(config=SimpleNamespace(**values))


class RuntimeTests(unittest.TestCase):
    # The pytest entry below runs these process-global policy tests in isolation.
    __test__ = False

    def setUp(self):
        self.runtime = fresh()
        self.env = {'UNRELATED': 'keep', 'CUDA_VISIBLE_DEVICES': '0'}
        self.environment_patch = patch.object(os, 'environ', self.env)
        self.environment_patch.start()
        self.addCleanup(self.environment_patch.stop)
        self.assertFalse(self.runtime._loaded_jax_modules())

    def test_initial_policy_and_json_provenance(self):
        original = dict(self.env)
        result = self.runtime.configure_runtime()
        self.assertEqual(self.env, original | POLICY)
        self.assertIsNone(result['original_environment']['XLA_FLAGS'])
        self.assertEqual(result['effective_environment']['XLA_FLAGS'], POLICY['XLA_FLAGS'])
        self.assertTrue(result['configured_before_jax_import'])
        self.assertIsNone(result['observed_jax_config'])
        self.assertEqual(result['format'], 'tfrise.dna-runtime.v2')
        self.assertEqual(result['mode'], 'native')
        self.assertFalse(result['deterministic_ops_required'])
        self.assertFalse(result['bitwise_reproducibility_guaranteed'])
        self.assertTrue(result['persistent_compilation_cache'])
        self.assertIsNone(result['compilation_cache_directory'])
        json.dumps(result, allow_nan=False)
        self.assertFalse(self.runtime._loaded_jax_modules())

    def test_existing_identical_policy_is_accepted_and_recorded(self):
        self.env.update(POLICY)
        before = dict(self.env)
        result = self.runtime.configure_runtime()
        self.assertEqual(before, self.env)
        for key, value in POLICY.items():
            self.assertEqual(result['original_environment'][key], value)

    def test_empty_xla_flags_can_be_configured(self):
        self.env['XLA_FLAGS'] = ''
        result = self.runtime.configure_runtime()
        self.assertEqual(result['original_environment']['XLA_FLAGS'], '')
        self.assertEqual(self.env['XLA_FLAGS'], POLICY['XLA_FLAGS'])

    def test_all_required_conflicts_fail_before_any_write(self):
        conflicts = dict(XLA_FLAGS='--xla_gpu_autotune_level=0', JAX_PLATFORMS='cpu',
                         JAX_ENABLE_X64='true', XLA_CLIENT_MEM_FRACTION='0.80',
                         XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_ENABLE_COMPILATION_CACHE='false')
        for key, value in conflicts.items():
            with self.subTest(key=key):
                runtime = fresh()
                self.env.clear()
                self.env.update(UNRELATED='keep', **{key: value})
                before = dict(self.env)
                with self.assertRaisesRegex(runtime.RuntimeConfigurationError, key):
                    runtime.configure_runtime()
                self.assertEqual(self.env, before)
                self.assertIsNone(runtime._receipt)

    def test_forbidden_overrides_even_empty_or_false_are_rejected(self):
        for key in ('XLA_PYTHON_CLIENT_MEM_FRACTION', 'JAX_SKIP_CUDA_CONSTRAINTS_CHECK', 'JAX_DEFAULT_MATMUL_PRECISION'):
            for value in ('', 'false', '0'):
                with self.subTest(key=key, value=value):
                    runtime = fresh()
                    self.env.clear()
                    self.env[key] = value
                    before = dict(self.env)
                    with self.assertRaisesRegex(runtime.RuntimeConfigurationError, key):
                        runtime.configure_runtime()
                    self.assertEqual(self.env, before)

    def test_extra_duplicate_or_alternative_xla_flags_are_rejected(self):
        flag = '--xla_gpu_exclude_nondeterministic_ops=true'
        for value in (flag + ' ' + flag, flag + ' --xla_gpu_autotune_level=0',
                      '--xla_gpu_exclude_nondeterministic_ops=false', ' ' + flag):
            with self.subTest(value=value):
                runtime = fresh()
                self.env['XLA_FLAGS'] = value
                before = dict(self.env)
                with self.assertRaises(runtime.RuntimeConfigurationError):
                    runtime.configure_runtime()
                self.assertEqual(self.env, before)

    def test_import_before_configure_fails_even_with_matching_environment(self):
        self.env.update(POLICY)
        for name in ('jax', 'jax._src.config', 'jaxlib._jax', 'jax_plugins.xla_cuda13'):
            with self.subTest(module=name), patch.dict(sys.modules, {name: SimpleNamespace()}):
                runtime = fresh()
                before = dict(self.env)
                with self.assertRaisesRegex(runtime.RuntimeConfigurationError, 'before any JAX'):
                    runtime.configure_runtime()
                self.assertEqual(self.env, before)

    def test_receipt_allows_jax_import_and_readonly_reconfirmation(self):
        receipt = self.runtime.configure_runtime()
        before = dict(self.env)
        with patch.dict(sys.modules, {'jax': fake_jax(), 'jaxlib': SimpleNamespace()}):
            verified = self.runtime.configure_runtime()
            self.assertEqual(verified['original_environment'], receipt['original_environment'])
            self.assertFalse(verified['observed_jax_config']['jax_enable_x64'])
            self.assertEqual(verified, self.runtime.verify_runtime())
        self.assertEqual(self.env, before)

    def test_changed_environment_is_rejected_without_silent_repair(self):
        self.runtime.configure_runtime()
        for key in POLICY:
            with self.subTest(key=key):
                original = self.env[key]
                self.env[key] = 'tampered'
                before = dict(self.env)
                with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, key):
                    self.runtime.configure_runtime()
                self.assertEqual(self.env, before)
                self.env[key] = original

    def test_removed_setting_is_rejected(self):
        self.runtime.configure_runtime()
        del self.env['JAX_ENABLE_COMPILATION_CACHE']
        with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, 'JAX_ENABLE_COMPILATION_CACHE'):
            self.runtime.verify_runtime()
        self.assertNotIn('JAX_ENABLE_COMPILATION_CACHE', self.env)

    def test_added_override_or_cache_option_is_rejected(self):
        self.runtime.configure_runtime()
        for key in ('JAX_DEFAULT_MATMUL_PRECISION', 'JAX_COMPILATION_CACHE_DIR', 'XLA_FUTURE_FLAG', 'CUBLAS_WORKSPACE_CONFIG'):
            with self.subTest(key=key):
                self.env[key] = ''
                with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, key):
                    self.runtime.verify_runtime()
                del self.env[key]

    def test_loader_and_device_environment_changes_are_detected(self):
        self.runtime.configure_runtime()
        for key in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'LD_PRELOAD'):
            with self.subTest(key=key):
                previous = self.env.get(key)
                self.env[key] = 'changed'
                with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, key):
                    self.runtime.verify_runtime()
                if previous is None:
                    del self.env[key]
                else:
                    self.env[key] = previous

    def test_jax_config_update_cannot_bypass_environment_checks(self):
        self.runtime.configure_runtime()
        for key, value in dict(jax_platforms='cpu', jax_enable_x64=True,
                               jax_enable_compilation_cache=False, jax_compilation_cache_dir='/changed/cache',
                               jax_default_matmul_precision='highest').items():
            with self.subTest(key=key), patch.dict(sys.modules, {'jax': fake_jax(**{key: value})}):
                before = dict(self.env)
                with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, key):
                    self.runtime.verify_runtime()
                self.assertEqual(self.env, before)

    def test_incomplete_jax_import_fails_verification(self):
        self.runtime.configure_runtime()
        with patch.dict(sys.modules, {'jax': SimpleNamespace()}):
            with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, 'incomplete'):
                self.runtime.verify_runtime()

    def test_receipt_return_cannot_mutate_internal_authorization(self):
        result = self.runtime.configure_runtime()
        result['effective_environment']['JAX_ENABLE_X64'] = 'true'
        result['original_environment'].clear()
        result['pid'] = -1
        verified = self.runtime.verify_runtime()
        self.assertEqual(verified['effective_environment']['JAX_ENABLE_X64'], 'false')
        self.assertTrue(verified['original_environment'])
        self.assertEqual(verified['pid'], os.getpid())

    def test_new_module_cannot_claim_prior_configuration(self):
        self.runtime.configure_runtime()
        second = fresh()
        with patch.dict(sys.modules, {'jax': fake_jax()}):
            with self.assertRaisesRegex(second.RuntimeConfigurationError, 'before any JAX'):
                second.configure_runtime()

    def test_inherited_receipt_from_other_pid_is_rejected(self):
        self.runtime.configure_runtime()
        with patch.object(os, 'getpid', return_value=-1):
            with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, 'another process'):
                self.runtime.configure_runtime()

    def test_verify_before_configuration_fails(self):
        with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, 'must succeed'):
            self.runtime.verify_runtime()

    def test_partial_update_failure_rolls_back_owned_environment(self):
        class FailingEnvironment(dict):
            def update(self, values):
                for index, (key, value) in enumerate(values.items()):
                    self[key] = value
                    if index == 2:
                        raise OSError('injected environment update failure')
        env = FailingEnvironment({'XLA_FLAGS': '', 'UNRELATED': 'keep'})
        before = dict(env)
        with patch.object(os, 'environ', env):
            with self.assertRaisesRegex(OSError, 'injected'):
                self.runtime.configure_runtime()
        self.assertEqual(env, before)
        self.assertIsNone(self.runtime._receipt)

    def test_concurrent_calls_share_one_receipt(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(lambda unused: self.runtime.configure_runtime(), range(12)))
        self.assertTrue(all(value == receipts[0] for value in receipts))
        self.assertIsNone(receipts[0]['original_environment']['XLA_FLAGS'])
        self.assertEqual(self.env['XLA_FLAGS'], POLICY['XLA_FLAGS'])

    def test_deterministic_execution_requires_explicit_opt_in(self):
        self.env['TFRISE_DNA_RUNTIME_MODE'] = 'deterministic'
        result = self.runtime.configure_runtime()
        self.assertEqual(result['format'], 'tfrise.dna-runtime.v2')
        self.assertEqual(result['mode'], 'deterministic')
        self.assertTrue(result['deterministic_ops_required'])
        self.assertFalse(result['bitwise_reproducibility_guaranteed'])
        self.assertEqual(result['xla_flags'], '--xla_gpu_exclude_nondeterministic_ops=true')
        self.assertFalse(result['persistent_compilation_cache'])
        with patch.dict(sys.modules, {'jax': fake_jax(jax_enable_compilation_cache=False)}):
            self.assertEqual(self.runtime.verify_runtime()['mode'], 'deterministic')

    def test_unknown_mode_fails_without_environment_changes(self):
        for mode in ('', 'fast', 'NATIVE'):
            with self.subTest(mode=mode):
                self.env['TFRISE_DNA_RUNTIME_MODE'] = mode
                before = dict(self.env)
                runtime = fresh()
                with self.assertRaisesRegex(runtime.RuntimeConfigurationError, 'Unknown DNA runtime mode'):
                    runtime.configure_runtime()
                self.assertEqual(self.env, before)

    def test_native_rejects_deterministic_or_triton_override(self):
        for flags in ('--xla_gpu_exclude_nondeterministic_ops=true',
                      '--xla_gpu_enable_triton_gemm=false'):
            with self.subTest(flags=flags):
                self.env['XLA_FLAGS'] = flags
                before = dict(self.env)
                runtime = fresh()
                with self.assertRaisesRegex(runtime.RuntimeConfigurationError, 'XLA_FLAGS'):
                    runtime.configure_runtime()
                self.assertEqual(self.env, before)

    def test_opt_in_rejects_extra_flags_and_wrong_cache_policy(self):
        for key, value in (
            ('XLA_FLAGS', '--xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_enable_triton_gemm=false'),
            ('JAX_ENABLE_COMPILATION_CACHE', 'true'),
        ):
            with self.subTest(key=key):
                self.env.clear()
                self.env.update(TFRISE_DNA_RUNTIME_MODE='deterministic', **{key: value})
                before = dict(self.env)
                runtime = fresh()
                with self.assertRaisesRegex(runtime.RuntimeConfigurationError, key):
                    runtime.configure_runtime()
                self.assertEqual(self.env, before)

    def test_mode_cannot_change_after_configuration(self):
        self.env['TFRISE_DNA_RUNTIME_MODE'] = 'deterministic'
        self.runtime.configure_runtime()
        self.env['TFRISE_DNA_RUNTIME_MODE'] = 'native'
        with self.assertRaisesRegex(self.runtime.RuntimeConfigurationError, 'TFRISE_DNA_RUNTIME_MODE'):
            self.runtime.verify_runtime()

    def test_native_records_existing_cache_directory(self):
        self.env['JAX_COMPILATION_CACHE_DIR'] = '/tmp/explicit-cache'
        result = self.runtime.configure_runtime()
        self.assertEqual(result['compilation_cache_directory'], '/tmp/explicit-cache')
        with patch.dict(sys.modules, {'jax': fake_jax(jax_compilation_cache_dir='/tmp/explicit-cache')}):
            self.assertTrue(self.runtime.verify_runtime()['persistent_compilation_cache'])



def test_runtime_contract_in_fresh_process():
    """Keep JAX imports and environment changes in other tests independent."""
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Ran 26 tests" in result.stderr
    assert "OK" in result.stderr


if __name__ == '__main__':
    unittest.main(verbosity=2)
