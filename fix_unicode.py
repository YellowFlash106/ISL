import glob, os

arrow = chr(0x2192)  # →
for f in glob.glob(os.path.join("canon_sign", "*.py")):
    content = open(f, "r", encoding="utf-8").read()
    if arrow in content:
        content = content.replace(arrow, "->")
        open(f, "w", encoding="utf-8").write(content)
        print(f"Fixed: {f}")
print("Done")
