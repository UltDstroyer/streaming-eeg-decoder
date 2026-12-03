"""Read selected members of large ZIP archives over HTTP byte ranges."""

import io
import re
from urllib.request import Request, urlopen


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.offset, self.size, self.buffer = self.fetch("-65536")

    def fetch(self, span):
        separator = "&" if "?" in self.url else "?"
        request = Request(f"{self.url}{separator}range={span}", headers={"Range": f"bytes={span}"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match:
                        raise OSError(f"Server refused byte range {span} for {self.url}.")
                    first, last, size = map(int, match.groups())
                    expected_start = max(0, size + int(span)) if span.startswith("-") else int(span.split("-")[0])
                    if first != expected_start:
                        raise OSError(f"Server returned the wrong byte range for {self.url}.")
                    data = response.read()
                    if len(data) != last - first + 1:
                        raise OSError(f"Incomplete byte range for {self.url}.")
                    return first, size, data
            except OSError:
                if attempt == 2:
                    raise

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        positions = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = positions[whence] + offset
        if position < 0:
            raise OSError("Negative archive offset.")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        if not size:
            return b""
        end = self.position + size
        if not self.offset <= self.position or end > self.offset + len(self.buffer):
            fetch_end = min(self.size, self.position + max(size, 65536))
            self.offset, _, self.buffer = self.fetch(f"{self.position}-{fetch_end - 1}")
        start = self.position - self.offset
        self.position = end
        return self.buffer[start:start + size]
