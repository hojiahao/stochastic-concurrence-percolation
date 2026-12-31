"""Download the primary sources used in the bounded equivalence audit."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
from urllib.request import Request, urlopen

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "tan_ho_chuang_2024_v3": "https://arxiv.org/pdf/2306.13262v3",
    "damore_clementi_natale_2020_v1": "https://arxiv.org/pdf/2005.07423v1",
    "perron_vasudevan_vojnovic_2008_tr": "https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2008-114-1.pdf",
}


def obtain(item):
    name, url = item
    rec = {"name": name, "url": url, "utc": datetime.now(timezone.utc).isoformat()}
    try:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0 Academic source verification"})
        with urlopen(request, timeout=45) as response:
            payload = response.read()
            rec.update(status=response.status, final_url=response.url)
        if not payload.startswith(b"%PDF"):
            raise ValueError("The response is not a PDF")
        target = ROOT / (name + ".pdf")
        target.write_bytes(payload)
        reader = PdfReader(target)
        pages = [f"PDF PAGE {i+1}\n{page.extract_text()}" for i, page in enumerate(reader.pages)]
        target.with_suffix(".txt").write_text("\n\n".join(pages), encoding="utf-8")
        rec.update(sha256=sha256(payload).hexdigest(), bytes=len(payload), pages=len(pages), saved=True)
    except Exception as err:
        rec.update(saved=False, error=str(err))
    return rec


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(obtain, SOURCES.items()))
    (ROOT / "primary_source_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))
