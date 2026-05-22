from pathlib import Path
p = Path(__file__).parent / 'dataset'
print('dataset path:', p)
print('exists:', p.exists())
for x in sorted(p.iterdir()):
    print('-', x.name)
