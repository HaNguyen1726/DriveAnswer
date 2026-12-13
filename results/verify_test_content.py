import hashlib,zipfile,sys
from pathlib import Path
archive=Path(sys.argv[1]); reference=Path(__file__).with_name('uploaded_test_content_sha256.txt'); expected=dict((n,h) for h,n in (l.split('  ',1) for l in reference.read_text().splitlines()))
actual=hashlib.sha256(archive.read_bytes()).hexdigest(); print('Archive SHA256:',actual)
with zipfile.ZipFile(archive) as z:
 bad=[n for n,h in expected.items() if n not in z.namelist() or hashlib.sha256(z.read(n)).hexdigest()!=h]
 print('Content matches:',len(expected)-len(bad),'/',len(expected)); print('Mismatches:',bad)
 if bad or actual!='add141138d7ef84b736779b6df691b3cd6c3a8f71425b4bad09493a3dc404c7b':sys.exit('Cannot establish exact inference content equivalence')
 print('PASS: inference archive and all referenced image/manifest bytes match')
