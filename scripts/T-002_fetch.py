"""[T-002] Download + integrity-check one sequence (EuRoC MH via ETH Research Collection range fetch, TUM fr1 via cvg.cit.tum.de).
usage: python -I scripts/T-002_fetch.py <seq>
Writes downloads/<seq>.zip|.tgz (kept), extracts to data/euroc/<seq>/mav0/... or data/tum/<seq>/..., and writes
results/T-002/status/<seq>.json {seq, status, bytes, n_images, source_url, attempts, checks, error}.
One download attempt plus at most one re-download (ticket rule)."""
import json
import struct
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "downloads"
STATUS = ROOT / "results" / "T-002" / "status"
MH_OUTER = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/7b2419c1-62b5-4714-b7f8-485e5fe3e5fe/content"
TUM_URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/{}.tgz"
CHUNK = 32 << 20
CHUNK_RETRIES = [0]
SLOW_WINDOW_S, SLOW_MIN_BYTES = 120, 24e6  # TUM single stream: < 0.2 MB/s over 2 min counts as a failed attempt
UA = {"User-Agent": "python-urllib/3.11 (dataset download)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class HttpRangeFile:
    """Minimal seekable read-only file over HTTP range requests (only used to read the outer zip's directory)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", **UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", **UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        self.pos += len(data)
        return data


def range_download(url, start, length, dst, workers=4):
    """Parallel ranged download of bytes [start, start+length) into dst (preallocated)."""
    with open(dst, "wb") as w:
        w.truncate(length)
    lock = threading.Lock()
    parts = [(o, min(CHUNK, length - o)) for o in range(0, length, CHUNK)]

    def get(p):
        off, n = p
        for k in range(3):  # transport-level retry of one 32 MB range request (counted in CHUNK_RETRIES)
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start + off}-{start + off + n - 1}", **UA})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != n:
                    raise IOError(f"short read at {off}: {len(data)} != {n}")
                break
            except Exception:  # noqa: BLE001
                with lock:
                    CHUNK_RETRIES[0] += 1
                if k == 2:
                    raise
                time.sleep(5)
        with lock, open(dst, "r+b") as w:
            w.seek(off)
            w.write(data)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(get, parts))


def inflate(src, dst, method):
    dec = zlib.decompressobj(-15) if method == 8 else None
    with open(src, "rb") as f, open(dst, "wb") as w:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            w.write(dec.decompress(b) if dec else b)
        if dec:
            w.write(dec.flush())


def crc_file(p):
    c = 0
    with open(p, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def rows(p):
    with open(p, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip() and not line.startswith("#"))


def euroc(seq, st):
    url = MH_OUTER
    st["source_url"] = url + f" :: machine_hall/{seq}/{seq}.zip"
    f = HttpRangeFile(url)
    z = zipfile.ZipFile(f)
    info = [i for i in z.infolist() if i.filename == f"machine_hall/{seq}/{seq}.zip"]
    assert len(info) == 1, f"entry for {seq} not found in machine_hall.zip"
    i = info[0]
    f.seek(i.header_offset)
    sig, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", f.read(30))
    assert sig == 0x04034B50 and method in (0, 8), f"unexpected local header sig={sig:#x} method={method}"
    start = i.header_offset + 30 + nlen + elen
    dst = DL / f"{seq}.zip"
    st["expected_bytes"], st["expected_crc32"] = i.file_size, f"{i.CRC:08x}"
    for attempt in (1, 2):
        st["attempts"] = attempt
        try:
            if not (dst.exists() and dst.stat().st_size == i.file_size and crc_file(dst) == i.CRC):
                t0 = time.time()
                raw = DL / f"{seq}.zip.deflate.part"
                range_download(url, start, i.compress_size, raw)
                inflate(raw, dst.with_suffix(".zip.part"), method)
                dst.with_suffix(".zip.part").replace(dst)
                raw.unlink()  # temporary raw (compressed) byte range; the decoded inner zip is kept
                log(f"{seq}: downloaded {i.file_size / 1e9:.2f} GB in {time.time() - t0:.0f}s")
            c = crc_file(dst)
            ok = c == i.CRC and dst.stat().st_size == i.file_size
            st["checks"]["archive_crc32_matches_outer_directory"] = ok
            if not ok:
                raise IOError(f"CRC mismatch {c:08x} != {i.CRC:08x}")
            break
        except Exception as e:  # noqa: BLE001
            st.setdefault("attempt_errors", []).append(repr(e))
            log(f"{seq}: attempt {attempt} failed: {e!r}")
            if attempt == 2:
                raise
    out = ROOT / "data" / "euroc" / seq
    with zipfile.ZipFile(dst) as zz:
        members = [m for m in zz.namelist() if not m.startswith("__MACOSX/") and not m.endswith(".DS_Store")]
        zz.extractall(out, members=members)  # zipfile verifies each member's CRC while extracting
    st["checks"]["all_member_crc_ok_on_extract"] = True
    m = out / "mav0"
    n_img = 0
    for cam in ["cam0", "cam1"]:
        n = len(list((m / cam / "data").glob("*.png")))
        r = rows(m / cam / "data.csv")
        st["checks"][f"{cam}_png_eq_csv_gt1500"] = n == r and n > 1500
        st[f"n_{cam}"], st[f"rows_{cam}"] = n, r
        n_img += n
    st["checks"]["cam0_sensor_yaml"] = (m / "cam0" / "sensor.yaml").exists()
    st["checks"]["gt_in_droid_repo"] = (ROOT / "external" / "DROID-SLAM" / "data" / "euroc_groundtruth" / f"{seq}.txt").exists()
    st["n_images"], st["bytes"] = n_img, dst.stat().st_size


def tum(seq, st, first_attempt=1):
    url = TUM_URL.format(seq)
    st["source_url"] = url
    st["slow_abort_rule"] = f"attempt aborted if < {SLOW_MIN_BYTES / 1e6:.0f} MB arrive in a {SLOW_WINDOW_S} s window"
    dst = DL / f"{seq}.tgz"
    out_root = ROOT / "data" / "tum"
    out_root.mkdir(parents=True, exist_ok=True)
    for attempt in range(first_attempt, 3):
        st["attempts"] = attempt
        try:
            if attempt == 2 or not dst.exists():
                t0 = time.time()
                part = dst.with_suffix(".tgz.part")
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as w:
                    st["final_url"] = r.geturl()
                    total = int(r.headers.get("Content-Length", -1))
                    win_t, win_b = time.time(), 0
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        w.write(b)
                        win_b += len(b)
                        now = time.time()
                        if now - win_t >= SLOW_WINDOW_S:
                            if win_b < SLOW_MIN_BYTES:
                                raise IOError(f"slow connection: {win_b / 1e6:.1f} MB in {now - win_t:.0f} s "
                                              f"at {part.stat().st_size / 1e6:.0f} MB")
                            win_t, win_b = now, 0
                if total >= 0 and part.stat().st_size != total:
                    raise IOError(f"size {part.stat().st_size} != Content-Length {total}")
                part.replace(dst)
                st["checks"]["size_eq_content_length"] = total < 0 or dst.stat().st_size == total
                log(f"{seq}: downloaded {dst.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s")
            # gzip CRC32 + ISIZE are verified when the stream is read to the end; tar headers checksummed per member
            with tarfile.open(dst, "r:gz") as t:
                names = t.getnames()
                assert all(n == seq or n.startswith(seq + "/") for n in names), "unexpected paths in tgz"
                t.extractall(out_root, filter="data")
            st["checks"]["gzip_crc_and_tar_read_ok"] = True
            break
        except Exception as e:  # noqa: BLE001
            st.setdefault("attempt_errors", []).append(repr(e))
            log(f"{seq}: attempt {attempt} failed: {e!r}")
            if attempt == 2:
                raise
    d = out_root / seq
    n_img = 0
    for kind in ["rgb", "depth"]:
        n = len(list((d / kind).glob("*.png")))
        r = rows(d / f"{kind}.txt")
        st["checks"][f"{kind}_png_eq_txt_gt300"] = n == r and n > 300
        st[f"n_{kind}"], st[f"rows_{kind}"] = n, r
        n_img += n
    g = d / "groundtruth.txt"
    st["gt_rows"] = rows(g) if g.exists() else 0
    st["checks"]["groundtruth_gt100_rows"] = st["gt_rows"] > 100
    st["n_images"], st["bytes"] = n_img, dst.stat().st_size


def main():
    seq = sys.argv[1]
    DL.mkdir(exist_ok=True)
    STATUS.mkdir(parents=True, exist_ok=True)
    st = {"seq": seq, "status": "running", "checks": {}, "t_start": time.time()}
    first = 1
    if len(sys.argv) > 3 and sys.argv[2] == "--prior-attempt-error":
        # re-download after attempt 1 was terminated from outside (stalled connection); this run is attempt 2 of 2
        st["attempt_errors"], first = [sys.argv[3]], 2
    try:
        if seq.startswith("MH_"):
            euroc(seq, st)
        else:
            tum(seq, st, first)
        st["status"] = "ok" if all(st["checks"].values()) else "failed"
    except Exception as e:  # noqa: BLE001
        st["status"], st["error"] = "failed", repr(e)
        traceback.print_exc()
    st["t_end"] = time.time()
    st["chunk_retries"] = CHUNK_RETRIES[0]
    (STATUS / f"{seq}.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    log(f"{seq}: status={st['status']} n_images={st.get('n_images')} bytes={st.get('bytes')} checks={st['checks']}")
    sys.exit(0 if st["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
