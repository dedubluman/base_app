"""Own float -> yuv420p (BT.709 limited range) conversion = the ONLY quantisation; ffmpeg only runs x264 on the raw planes (swscale's 16->8 bit dithering adds ~10x Laplacian noise in smooth water).
chroma: [1 2 1]/4 horizontally (left-sited) + 2-row average, rounding to nearest.  Optional TPDF dither on Y only (default off)."""
import subprocess, numpy as np
class Encoder3:
    def __init__(self, src, dst, info, crf=16, preset="slow", dither=0.0, extra=None):
        self.w, self.h = info.width, info.height; self.dither = dither; self.rng = np.random.default_rng(7)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{self.w}x{self.h}", "-r", str(info.fps), "-i", "-", "-i", str(src), "-map", "0:v:0"]
        if info.has_audio: cmd += ["-map", "1:a:0", "-c:a", "copy"]
        cmd += ["-c:v", "libx264", "-profile:v", "high", "-preset", preset, "-crf", str(crf)] + (["-x264-params", extra] if extra else [])
        cmd += ["-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(dst)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    def write(self, rgb):
        x = np.clip(rgb, 0, 1).astype(np.float32); r, g, b = x[..., 0], x[..., 1], x[..., 2]
        yp = 0.2126 * r + 0.7152 * g + 0.0722 * b; cb = (b - yp) / 1.8556; cr = (r - yp) / 1.5748
        Y = 16 + 219 * yp
        if self.dither > 0: Y = Y + self.dither * (self.rng.random(Y.shape, np.float32) - self.rng.random(Y.shape, np.float32))
        def sub(c):
            p = np.pad(c, ((0, 0), (1, 1)), mode="edge"); hz = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4; hz = hz[:, ::2]
            return (hz[0::2] + hz[1::2]) / 2
        Cb = 128 + 224 * sub(cb); Cr = 128 + 224 * sub(cr)
        q = lambda a: np.clip(np.floor(a + 0.5), 0, 255).astype(np.uint8)
        self.proc.stdin.write(q(Y).tobytes()); self.proc.stdin.write(q(Cb).tobytes()); self.proc.stdin.write(q(Cr).tobytes())
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0: raise RuntimeError("ffmpeg encode failed")
