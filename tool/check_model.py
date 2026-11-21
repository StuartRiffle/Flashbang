import argparse, ctypes, json, struct, subprocess, sys, tempfile, zipfile
from pathlib import Path
from model_zip import entry


def fixture(path, large=False, compression=zipfile.ZIP_STORED, size=2048, comment=b"EOCD-looking bytes PK\x05\x06 inside a ZIP comment"):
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
            z.writestr("manifest.txt", f"root .\nhp test 7\nt a fp32 {size} text/a\n")
            z.writestr("mtp.manifest.txt", "root .\nt draft fp32 1 mtp/a\n")
            z.writestr("mtp/a", bytes(4))
            z.writestr("draft_vocab.bin", struct.pack("<i", 7))
            if compression:
                z.writestr("text/a", bytes(range(256)) * 32)
            else:
                with entry(z, "text/a", 8192) as out:
                    out.write(bytes(range(256)) * 32)
            z.comment = comment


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
        b = (root / "small.zip").read_bytes()
        (root / "truncated.zip").write_bytes(b[:-70])
        bad = bytearray(b)
        struct.pack_into("<I", bad, bad.index(b"PK\x01\x02") + 42, len(b) - 1)
        (root / "bad-offset.zip").write_bytes(bad)
        fixture(root / "duplicate.zip", comment=b"")
        with zipfile.ZipFile(root / "duplicate.zip", "a") as z:
            z.writestr("text/a", bytes(8192))
        subprocess.run([str(args.exe.resolve()), str(root)], check=True)


if __name__ == "__main__":
    main()
