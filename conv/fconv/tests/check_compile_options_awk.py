"""Compile-option extraction must work with both mawk and GNU awk."""
from pathlib import Path
import json
import re
import shutil
import subprocess

repo = Path(__file__).resolve().parents[3]
source = (repo / 'scripts/util/gen_compile_option.sh').read_text()
match = re.search(r'''compile_options=\$\(echo "\$json_line" \| awk '(.*?)'\)''', source, re.S)
assert match, 'Production compile-options extractor not found'
program = match.group(1)
cases = [
    ('', None),
    ('{"name":"Fconv", "auto_sync":false}', None),
    ('{"name":"Test", "compile_options": {"ascend910b":["--flag=true","-O3"]}},',
     {'ascend910b':['--flag=true','-O3']}),
]
count = 0
for name in ('awk', 'mawk', 'gawk'):
    binary = shutil.which(name)
    if binary is None:
        continue
    for line, expected in cases:
        result = subprocess.run([binary, program], input=line+'\n', text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        value = json.loads(result.stdout) if result.stdout.strip() else None
        assert value == expected, result.stdout
        count += 1
print(f'PASS: {count} compile-option extractions across available awk implementations')
