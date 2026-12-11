import argparse, ctypes, hashlib, json, struct, subprocess, sys, tempfile, zipfile
from pathlib import Path
from model_zip import entry


def fixture(path, large=False, compression=zipfile.ZIP_STORED, size=2048, comment=b"EOCD-looking bytes PK\x05\x06 inside a ZIP comment",
            parts="text/p.0+text/p.1+text/p.2"):
    with path.open("w+b") as f:
        if large:
            if sys.platform == "win32":
                import msvcrt
                n = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.DeviceIoControl(ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno())),
                         0x900C4, None, 0, None, 0, ctypes.byref(n), None)
                if not ok:
                    raise ctypes.WinError()
            f.seek((1 << 32) + 123)
            f.write(b"\0")
        with zipfile.ZipFile(f, "a", compression=compression) as z:
            # p: a tensor in three parts (as tool/model_zip.py stores those over its limit), 8 rows of 256 bytes each
            z.writestr("manifest.txt", f"root .\nhp test 7\nt a fp32 {size} text/a\nt p fp32 64 24 {parts}\n")
            z.writestr("mtp.manifest.txt", "root .\nt draft fp32 1 mtp/a\n")
            z.writestr("mtp/a", bytes(4))
            z.writestr("draft_vocab.bin", struct.pack("<i", 7))
            pb = bytes(i % 251 for i in range(6144))
            if compression:
                z.writestr("text/a", bytes(range(256)) * 32)
                for k in range(3):
                    z.writestr(f"text/p.{k}", pb[k * 2048:(k + 1) * 2048])
            else:
                with entry(z, "text/a", 8192) as out:
                    out.write(bytes(range(256)) * 32)
                for k in range(3):
                    with entry(z, f"text/p.{k}", 2048) as out:
                        out.write(pb[k * 2048:(k + 1) * 2048])
            z.writestr("sha256sums.json", json.dumps({"text/a": hashlib.sha256(bytes(range(256)) * 32).hexdigest()}))
            z.comment = comment


def patch(path, base, name="a"):   # a patch of tensor <name>, made over a tensor whose entry's SHA-256 is base
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("patch.manifest.txt", f"root .\nbase {name} {base}\nt {name} fp32 2048 patch/a\n")
        with entry(z, "patch/a", 8192) as out:
            out.write(bytes(255 - i % 256 for i in range(8192)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe", type=Path, help="compiled tool/check_model.cpp")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="flashbang-zip-") as tmp:
        root = Path(tmp)
        fixture(root / "small.zip")
        fixture(root / "large.zip", large=True)
        fixture(root / "compressed.zip", compression=zipfile.ZIP_DEFLATED)
        fixture(root / "bad-size.zip", size=2047)
        fixture(root / "missing-part.zip", parts="text/p.0+text/p.3+text/p.2")
        b = (root / "small.zip").read_bytes()
        (root / "truncated.zip").write_bytes(b[:-70])
        bad = bytearray(b)
        struct.pack_into("<I", bad, bad.index(b"PK\x01\x02") + 42, len(b) - 1)
        (root / "bad-offset.zip").write_bytes(bad)
        fixture(root / "duplicate.zip", comment=b"")
        with zipfile.ZipFile(root / "duplicate.zip", "a") as z:
            z.writestr("text/a", bytes(8192))
        a = hashlib.sha256(bytes(range(256)) * 32).hexdigest()
        patch(root / "patch.zip", a)
        patch(root / "patch-other-build.zip", hashlib.sha256(b"another build").hexdigest())
        patch(root / "patch-no-tensor.zip", a, name="b")
        subprocess.run([str(args.exe.resolve()), str(root)], check=True)


if __name__ == "__main__":
    main()
