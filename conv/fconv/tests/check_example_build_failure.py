"""A failed example compilation must never execute an older binary."""
from pathlib import Path
import subprocess
import tempfile

repo = Path(__file__).resolve().parents[3]
source = (repo / 'build.sh').read_text()
function = source[source.index('build_single_example() {'):source.index('\nbuild_example() {')]
with tempfile.TemporaryDirectory(prefix='fconv_build_failure_') as tmp:
    root = Path(tmp)
    marker = root / 'stale_binary_ran'
    for pattern in ('test_aclnn_', 'test_geir_'):
        executable = root / (pattern + 'fconv')
        executable.write_text(f'#!/bin/bash\ntouch "{marker}"\n')
        executable.chmod(0o755)
    for mode, package in (('eager','cust'),('eager',''),('graph','')):
        for legacy in (False,True):
            lib = root / 'libascendcl.so'
            if legacy:
                lib.touch()
            elif lib.exists():
                lib.unlink()
            script = '''set -e
usage() { return 1; }
g++() {
  if [[ "$EXAMPLE_MODE" == eager && "$PKG_MODE" == cust ]]; then
    case " $* " in
      *" -lcust_opapi -lopapi_nn "*) ;;
      *) return 43 ;;
    esac
    case " $* " in
      *" -L $EAGER_LIBRARY_OPP_PATH "*) ;;
      *) return 44 ;;
    esac
  fi
  return 42
}
'''+function+'''
BUILD_PATH="$1"
EAGER_LIBRARY_PATH="$1"
EAGER_LIBRARY_OPP_PATH="$1"
ASCEND_HOME_PATH="$1"
OP_NAME=fconv
example=fconv
ENABLE_SIMULATOR=FALSE
ASCEND_CUSTOM_OPP_PATH=
VENDOR_NAME=custom
EXAMPLE_MODE="$2"
PKG_MODE="$3"
pattern=test_aclnn_
if [[ "$EXAMPLE_MODE" == graph ]]; then pattern=test_geir_; fi
# Calling the function in a conditional reproduces Bash disabling errexit.
if build_single_example; then exit 99; else exit "$?"; fi
'''
            result = subprocess.run(['bash','-c',script,'test',str(root),mode,package],capture_output=True,text=True)
            assert result.returncode==42, result.stdout+result.stderr
            assert not marker.exists(), 'Compilation failed but a stale example ran'
    # A successful compile must retain early configuration lines and preserve
    # the actual test exit code when displaying the complete Fconv output.
    executable=root/'test_aclnn_fconv'
    for code in (0,7):
        executable.write_text('#!/bin/bash\n'
                              'echo "shapeInput = large shape"\n'
                              'echo "dtype = bf16; bias = yes"\n'
                              'for n in {1..20}; do echo "metric $n"; done\n'
                              f'exit {code}\n')
        executable.chmod(0o755)
        successful_compile=script.replace('  return 42\n}', '  return 0\n}')
        result=subprocess.run(['bash','-c',successful_compile,'test',str(root),'eager','cust'],
                              text=True,capture_output=True)
        assert result.returncode==(99 if code==0 else code),result.stdout+result.stderr
        assert 'shapeInput = large shape' in result.stdout,result.stdout
        assert 'dtype = bf16; bias = yes' in result.stdout,result.stdout
print('PASS: all 6 example build paths return compiler failure without running a stale binary')
print('PASS: Fconv build output retains configuration and the test exit code')
