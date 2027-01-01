/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

#include "MuseVisionImage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace tinycoder::musevision {
    namespace {
        uint32_t be32(const uint8_t *q) {
            return (static_cast<uint32_t>(q[0]) << 24) | (static_cast<uint32_t>(q[1]) << 16) |
                   (static_cast<uint32_t>(q[2]) << 8) | static_cast<uint32_t>(q[3]);
        }
        uint32_t crc32(const uint8_t *d, size_t n) {
            uint32_t c = 0xFFFFFFFFu;
            for (size_t i = 0; i < n; ++i) {
                c ^= d[i];
                for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
            return c ^ 0xFFFFFFFFu;
        }
        uint32_t adler32(const uint8_t *d, size_t n) {
            uint32_t s1 = 1, s2 = 0;
            for (size_t i = 0; i < n; ++i) {
                s1 = (s1 + d[i]) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            return (s2 << 16) | s1;
        }
        struct Bits {
            const uint8_t *d = nullptr;
            size_t n = 0, pos = 0;
            uint32_t b = 0;
            int nb = 0;
            bool get(uint32_t &v, int k) {
                while (nb < k) {
                    if (pos >= n) return false;
                    b |= static_cast<uint32_t>(d[pos++]) << nb;
                    nb += 8;
                }
                v = b & ((1u << k) - 1u);
                b >>= k;
                nb -= k;
                return true;
            }
            void align() {
                b = 0;
                nb = 0;
            }
        };
        struct Huff {
            int count[16] = {};
            int symbol[320] = {};
        };
        bool construct(Huff &h, const uint8_t *len, int n) {
            std::memset(h.count, 0, sizeof(h.count));
            for (int i = 0; i < n; ++i) h.count[len[i]]++;
            if (h.count[0] == n) return true;
            int left = 1;
            for (int l = 1; l <= 15; ++l) {
                left <<= 1;
                left -= h.count[l];
                if (left < 0) return false;
            }
            int offs[16] = {};
            for (int l = 1; l < 15; ++l) offs[l + 1] = offs[l] + h.count[l];
            for (int i = 0; i < n; ++i)
                if (len[i]) h.symbol[offs[len[i]]++] = i;
            return true;
        }
        bool decodeHuff(Bits &br, const Huff &h, int &sym) {
            int code = 0, first = 0, index = 0;
            for (int l = 1; l <= 15; ++l) {
                uint32_t bit = 0;
                if (!br.get(bit, 1)) return false;
                code |= static_cast<int>(bit);
                const int count = h.count[l];
                if (code - count < first) {
                    sym = h.symbol[index + (code - first)];
                    return true;
                }
                index += count;
                first += count;
                first <<= 1;
                code <<= 1;
            }
            return false;
        }
        bool inflateRaw(const uint8_t *src, size_t len, std::vector<uint8_t> &out) {
            static const int lb[] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                     35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
            static const int le[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                     2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
            static const int db[] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
                                     193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
                                     6145, 8193, 12289, 16385, 24577};
            static const int de[] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                     6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
            Bits br;
            br.d = src;
            br.n = len;
            int last = 0;
            while (!last) {
                uint32_t v = 0, t = 0;
                if (!br.get(v, 1) || !br.get(t, 2)) return false;
                last = static_cast<int>(v);
                if (t == 0) {
                    br.align();
                    if (br.pos + 4 > br.n) return false;
                    const int l = br.d[br.pos] | (br.d[br.pos + 1] << 8);
                    const int nl = br.d[br.pos + 2] | (br.d[br.pos + 3] << 8);
                    if ((l ^ 0xFFFF) != nl) return false;
                    br.pos += 4;
                    if (br.pos + static_cast<size_t>(l) > br.n) return false;
                    out.insert(out.end(), br.d + br.pos, br.d + br.pos + l);
                    br.pos += static_cast<size_t>(l);
                    continue;
                }
                Huff lit, dst;
                if (t == 1) {
                    uint8_t ll[288], dd[32];
                    for (int i = 0; i < 144; ++i) ll[i] = 8;
                    for (int i = 144; i < 256; ++i) ll[i] = 9;
                    for (int i = 256; i < 280; ++i) ll[i] = 7;
                    for (int i = 280; i < 288; ++i) ll[i] = 8;
                    for (int i = 0; i < 32; ++i) dd[i] = 5;
                    if (!construct(lit, ll, 288) || !construct(dst, dd, 32)) return false;
                } else if (t == 2) {
                    static const int order[] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3,
                                                13, 2, 14, 1, 15};
                    uint32_t hlit = 0, hdist = 0, hclen = 0;
                    if (!br.get(hlit, 5) || !br.get(hdist, 5) || !br.get(hclen, 4)) return false;
                    const int nlit = static_cast<int>(hlit) + 257;
                    const int ndist = static_cast<int>(hdist) + 1;
                    const int nclen = static_cast<int>(hclen) + 4;
                    if (nlit > 286 || ndist > 30) return false;
                    uint8_t cl[19] = {};
                    for (int i = 0; i < nclen; ++i) {
                        uint32_t v2 = 0;
                        if (!br.get(v2, 3)) return false;
                        cl[order[i]] = static_cast<uint8_t>(v2);
                    }
                    Huff ch;
                    if (!construct(ch, cl, 19)) return false;
                    std::vector<uint8_t> len(static_cast<size_t>(nlit + ndist), 0);
                    int i = 0;
                    while (i < nlit + ndist) {
                        int sym = 0;
                        if (!decodeHuff(br, ch, sym)) return false;
                        if (sym < 16) {
                            len[static_cast<size_t>(i++)] = static_cast<uint8_t>(sym);
                        } else {
                            int rep = 0;
                            uint8_t val = 0;
                            if (sym == 16) {
                                if (i == 0) return false;
                                uint32_t v2 = 0;
                                if (!br.get(v2, 2)) return false;
                                rep = 3 + static_cast<int>(v2);
                                val = len[static_cast<size_t>(i - 1)];
                            } else if (sym == 17) {
                                uint32_t v2 = 0;
                                if (!br.get(v2, 3)) return false;
                                rep = 3 + static_cast<int>(v2);
                            } else {
                                uint32_t v2 = 0;
                                if (!br.get(v2, 7)) return false;
                                rep = 11 + static_cast<int>(v2);
                            }
                            if (i + rep > nlit + ndist) return false;
                            for (int k = 0; k < rep; ++k) len[static_cast<size_t>(i++)] = val;
                        }
                    }
                    if (!construct(lit, len.data(), nlit) ||
                        !construct(dst, len.data() + nlit, ndist))
                        return false;
                } else {
                    return false;
                }
                for (;;) {
                    int sym = 0;
                    if (!decodeHuff(br, lit, sym)) return false;
                    if (sym < 256) {
                        out.push_back(static_cast<uint8_t>(sym));
                    } else if (sym == 256) {
                        break;
                    } else {
                        const int li = sym - 257;
                        if (li < 0 || li >= 29) return false;
                        uint32_t ex = 0;
                        if (!br.get(ex, le[li])) return false;
                        const int l = lb[li] + static_cast<int>(ex);
                        int ds = 0;
                        if (!decodeHuff(br, dst, ds)) return false;
                        if (ds < 0 || ds >= 30) return false;
                        uint32_t exd = 0;
                        if (!br.get(exd, de[ds])) return false;
                        const int dist = db[ds] + static_cast<int>(exd);
                        if (dist <= 0 || static_cast<size_t>(dist) > out.size()) return false;
                        for (int k = 0; k < l; ++k) out.push_back(out[out.size() - dist]);
                    }
                }
            }
            return true;
        }
        bool inflateZlib(const uint8_t *src, size_t len, std::vector<uint8_t> &out) {
            if (len < 6) return false;
            const uint8_t cmf = src[0], flg = src[1];
            if ((cmf & 0x0F) != 8 || (((static_cast<uint32_t>(cmf) << 8) | flg) % 31) != 0 ||
                (flg & 0x20))
                return false;
            if (!inflateRaw(src + 2, len - 6, out)) return false;
            return adler32(out.data(), out.size()) == be32(src + len - 4);
        }

        bool decodePNG(const uint8_t *data, size_t n, std::vector<uint8_t> &rgb, uint32_t &width,
                       uint32_t &height, std::string &err) {
            if (n < 8 || std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) != 0) {
                err = "image: not a PNG";
                return false;
            }
            size_t pos = 8;
            uint32_t w = 0, h = 0;
            uint8_t depth = 0, ctype = 0, interlace = 0;
            std::vector<uint8_t> palette, zdata;
            while (pos + 8 <= n) {
                const uint32_t clen = be32(data + pos);
                const char type[4] = {static_cast<char>(data[pos + 4]),
                                      static_cast<char>(data[pos + 5]),
                                      static_cast<char>(data[pos + 6]),
                                      static_cast<char>(data[pos + 7])};
                pos += 8;
                if (pos + clen + 4 > n) {
                    err = "image: truncated PNG chunk";
                    return false;
                }
                const uint8_t *cd = data + pos;
                pos += clen;
                std::vector<uint8_t> cb;
                cb.insert(cb.end(), data + pos - clen - 4, cd + clen);
                if (crc32(cb.data(), cb.size()) != be32(data + pos)) {
                    err = "image: PNG CRC mismatch";
                    return false;
                }
                pos += 4;
                if (std::memcmp(type, "IHDR", 4) == 0) {
                    if (clen != 13) {
                        err = "image: bad IHDR";
                        return false;
                    }
                    w = be32(cd);
                    h = be32(cd + 4);
                    depth = cd[8];
                    ctype = cd[9];
                    interlace = cd[12];
                } else if (std::memcmp(type, "PLTE", 4) == 0) {
                    palette.assign(cd, cd + clen);
                } else if (std::memcmp(type, "IDAT", 4) == 0) {
                    zdata.insert(zdata.end(), cd, cd + clen);
                } else if (std::memcmp(type, "IEND", 4) == 0) {
                    break;
                }
            }
            if (w == 0 || h == 0 || depth != 8 || interlace != 0 ||
                (ctype != 0 && ctype != 2 && ctype != 3 && ctype != 4 && ctype != 6)) {
                err = "image: unsupported PNG format";
                return false;
            }
            const uint32_t ch = ctype == 0 ? 1 : ctype == 2 ? 3
                                         : ctype == 3       ? 1
                                         : ctype == 4       ? 2
                                                            : 4;
            const size_t stride = static_cast<size_t>(w) * ch;
            std::vector<uint8_t> raw;
            if (!inflateZlib(zdata.data(), zdata.size(), raw)) {
                err = "image: PNG inflate failed";
                return false;
            }
            if (raw.size() < (stride + 1) * h) {
                err = "image: PNG data too short";
                return false;
            }
            std::vector<uint8_t> img(stride * h);
            for (uint32_t y = 0; y < h; ++y) {
                const uint8_t *src = raw.data() + (stride + 1) * y;
                uint8_t *dst = img.data() + stride * y;
                const uint8_t f = src[0];
                for (size_t x = 0; x < stride; ++x) {
                    const int a = x >= ch ? dst[x - ch] : 0;
                    const int b = y > 0 ? dst[x - stride] : 0;
                    const int c = (x >= ch && y > 0) ? dst[x - ch - stride] : 0;
                    int v = src[1 + x];
                    if (f == 1) v += a;
                    else if (f == 2)
                        v += b;
                    else if (f == 3)
                        v += (a + b) / 2;
                    else if (f == 4) {
                        const int p = a + b - c;
                        const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
                        v += (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
                    } else if (f != 0) {
                        err = "image: bad PNG filter";
                        return false;
                    }
                    dst[x] = static_cast<uint8_t>(v & 0xFF);
                }
            }
            rgb.resize(static_cast<size_t>(w) * h * 3);
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t di = (static_cast<size_t>(y) * w + x) * 3;
                    const uint8_t *pix = img.data() + static_cast<size_t>(y) * stride;
                    if (ctype == 0) {
                        rgb[di] = rgb[di + 1] = rgb[di + 2] = pix[x];
                    } else if (ctype == 2) {
                        rgb[di] = pix[x * 3];
                        rgb[di + 1] = pix[x * 3 + 1];
                        rgb[di + 2] = pix[x * 3 + 2];
                    } else if (ctype == 3) {
                        const uint8_t idx = pix[x];
                        if (static_cast<size_t>(idx) * 3 + 2 >= palette.size()) {
                            err = "image: PNG palette index out of range";
                            return false;
                        }
                        rgb[di] = palette[idx * 3];
                        rgb[di + 1] = palette[idx * 3 + 1];
                        rgb[di + 2] = palette[idx * 3 + 2];
                    } else if (ctype == 4) {
                        rgb[di] = rgb[di + 1] = rgb[di + 2] = pix[x * 2];
                    } else {
                        rgb[di] = pix[x * 4];
                        rgb[di + 1] = pix[x * 4 + 1];
                        rgb[di + 2] = pix[x * 4 + 2];
                    }
                }
            }
            width = w;
            height = h;
            return true;
        }

        struct JHuff {
            uint8_t bits[17] = {};
            uint8_t vals[256] = {};
        };
        struct JBits {
            const uint8_t *d = nullptr;
            size_t n = 0, pos = 0;
            uint32_t b = 0;
            int nb = 0;
            int next() {
                if (nb == 0) {
                    if (pos >= n) return -1;
                    uint8_t byte = d[pos++];
                    if (byte == 0xFF) {
                        if (pos < n && d[pos] == 0x00) ++pos;
                        else {
                            --pos;
                            return -1;
                        }
                    }
                    b = byte;
                    nb = 8;
                }
                --nb;
                return static_cast<int>((b >> nb) & 1u);
            }
            int bits(int k) {
                int v = 0;
                for (int i = 0; i < k; ++i) {
                    const int bit = next();
                    if (bit < 0) return -1;
                    v = (v << 1) | bit;
                }
                return v;
            }
            int receive(int k) {
                if (k == 0) return 0;
                const int v = bits(k);
                if (v < 0) return 0;
                return v < (1 << (k - 1)) ? v - ((1 << k) - 1) : v;
            }
            void align() { nb = 0; }
        };
        bool jhuff(JBits &br, const JHuff &h, int &sym) {
            int code = 0, first = 0, index = 0;
            for (int l = 1; l <= 16; ++l) {
                const int bit = br.next();
                if (bit < 0) return false;
                code = (code << 1) | bit;
                const int count = h.bits[l];
                if (code - count < first) {
                    sym = h.vals[index + (code - first)];
                    return true;
                }
                index += count;
                first += count;
                first <<= 1;
            }
            return false;
        }
        int clamp8(double v) {
            return v <= 0.0 ? 0 : v >= 255.0 ? 255
                                             : static_cast<int>(v + 0.5);
        }
        void idct8(const int *blk, uint8_t *out, int stride) {
            static double cs[8][8];
            static bool init = false;
            if (!init) {
                for (int x = 0; x < 8; ++x)
                    for (int u = 0; u < 8; ++u)
                        cs[x][u] = std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16.0) *
                                   (u == 0 ? 0.7071067811865476 : 1.0);
                init = true;
            }
            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    double sum = 0.0;
                    for (int v = 0; v < 8; ++v)
                        for (int u = 0; u < 8; ++u) sum += blk[v * 8 + u] * cs[x][u] * cs[y][v];
                    out[y * stride + x] = static_cast<uint8_t>(clamp8(sum / 4.0 + 128.0));
                }
            }
        }
        struct JComp {
            uint8_t id = 0;
            int h = 1, v = 1, tq = 0, td = 0, ta = 0, dc = 0, pw = 0, ph = 0;
            std::vector<uint8_t> plane;
        };
        bool decodeJPEG(const uint8_t *data, size_t n, std::vector<uint8_t> &rgb, uint32_t &width,
                        uint32_t &height, std::string &err) {
            static const uint8_t zig[64] = {
                    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
                    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
                    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
            JComp comps[4];
            uint8_t quant[4][64] = {};
            JHuff huff[2][4];
            uint32_t W = 0, H = 0;
            int ncomp = 0, restartInterval = 0;
            std::vector<int> scan;
            size_t pos = 2;
            while (pos < n) {
                if (data[pos] != 0xFF) {
                    ++pos;
                    continue;
                }
                while (pos < n && data[pos] == 0xFF) ++pos;
                if (pos >= n) break;
                const uint8_t marker = data[pos++];
                if (marker == 0xD9) break;
                if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
                if (pos + 2 > n) {
                    err = "image: bad JPEG segment";
                    return false;
                }
                const uint16_t len = static_cast<uint16_t>((data[pos] << 8) | data[pos + 1]);
                pos += 2;
                if (len < 2 || pos + len - 2 > n) {
                    err = "image: bad JPEG segment";
                    return false;
                }
                const size_t segStart = pos;
                pos += len - 2;
                if (marker == 0xDB) {
                    size_t p2 = segStart;
                    while (p2 < segStart + len - 2) {
                        const uint8_t pq = data[p2] >> 4, tq = data[p2] & 0x0F;
                        ++p2;
                        if (pq != 0 || tq > 3) {
                            err = "image: unsupported DQT";
                            return false;
                        }
                        for (int i = 0; i < 64; ++i) quant[tq][zig[i]] = data[p2++];
                    }
                } else if (marker == 0xC4) {
                    size_t p2 = segStart;
                    while (p2 < segStart + len - 2) {
                        const uint8_t tc = data[p2] >> 4, th = data[p2] & 0x0F;
                        ++p2;
                        if (tc > 1 || th > 3) {
                            err = "image: unsupported DHT";
                            return false;
                        }
                        int total = 0;
                        for (int i = 1; i <= 16; ++i) {
                            huff[tc][th].bits[i] = data[p2++];
                            total += huff[tc][th].bits[i];
                        }
                        if (total > 256) {
                            err = "image: bad DHT";
                            return false;
                        }
                        std::memcpy(huff[tc][th].vals, data + p2, static_cast<size_t>(total));
                        p2 += static_cast<size_t>(total);
                    }
                } else if (marker == 0xC0) {
                    const uint8_t prec = data[segStart];
                    H = static_cast<uint32_t>((data[segStart + 1] << 8) | data[segStart + 2]);
                    W = static_cast<uint32_t>((data[segStart + 3] << 8) | data[segStart + 4]);
                    ncomp = data[segStart + 5];
                    if (prec != 8 || ncomp < 1 || ncomp > 4) {
                        err = "image: unsupported SOF";
                        return false;
                    }
                    for (int i = 0; i < ncomp; ++i) {
                        const uint8_t *cp = data + segStart + 6 + i * 3;
                        comps[i].id = cp[0];
                        comps[i].h = cp[1] >> 4;
                        comps[i].v = cp[1] & 0x0F;
                        comps[i].tq = cp[2];
                        if (comps[i].h < 1 || comps[i].v < 1 || comps[i].h > 4 || comps[i].v > 4 ||
                            comps[i].tq > 3) {
                            err = "image: unsupported component";
                            return false;
                        }
                    }
                } else if (marker == 0xC1 || marker == 0xC2) {
                    err = "image: progressive JPEG is not supported";
                    return false;
                } else if (marker == 0xDD) {
                    restartInterval = (data[segStart] << 8) | data[segStart + 1];
                } else if (marker == 0xDA) {
                    const int ns = data[segStart];
                    scan.clear();
                    if (ns < 1 || ns > ncomp) {
                        err = "image: bad SOS";
                        return false;
                    }
                    for (int i = 0; i < ns; ++i) {
                        const uint8_t cs = data[segStart + 1 + i * 2];
                        const uint8_t td = data[segStart + 2 + i * 2] >> 4;
                        const uint8_t ta = data[segStart + 2 + i * 2] & 0x0F;
                        int ci = -1;
                        for (int c = 0; c < ncomp; ++c)
                            if (comps[c].id == cs) ci = c;
                        if (ci < 0 || td > 3 || ta > 3) {
                            err = "image: bad SOS component";
                            return false;
                        }
                        comps[ci].td = td;
                        comps[ci].ta = ta;
                        scan.push_back(ci);
                    }
                    const uint8_t ss = data[segStart + 1 + ns * 2];
                    const uint8_t se = data[segStart + 2 + ns * 2];
                    const uint8_t ah = data[segStart + 3 + ns * 2] >> 4;
                    const uint8_t al = data[segStart + 3 + ns * 2] & 0x0F;
                    if (ss != 0 || se != 63 || ah != 0 || al != 0) {
                        err = "image: only baseline JPEG is supported";
                        return false;
                    }
                    int Hmax = 1, Vmax = 1;
                    for (int c = 0; c < ncomp; ++c) {
                        Hmax = std::max(Hmax, comps[c].h);
                        Vmax = std::max(Vmax, comps[c].v);
                    }
                    const int mcusX = static_cast<int>((W + Hmax * 8 - 1) / (Hmax * 8));
                    const int mcusY = static_cast<int>((H + Vmax * 8 - 1) / (Vmax * 8));
                    for (int c = 0; c < ncomp; ++c) {
                        comps[c].pw = mcusX * comps[c].h * 8;
                        comps[c].ph = mcusY * comps[c].v * 8;
                        comps[c].plane.assign(static_cast<size_t>(comps[c].pw) * comps[c].ph, 0);
                    }
                    JBits br;
                    br.d = data;
                    br.n = n;
                    br.pos = pos;
                    int mcuCount = 0;
                    for (int my = 0; my < mcusY; ++my) {
                        for (int mx = 0; mx < mcusX; ++mx) {
                            if (restartInterval > 0 && mcuCount > 0 &&
                                mcuCount % restartInterval == 0) {
                                br.align();
                                if (br.pos + 1 < n && data[br.pos] == 0xFF) {
                                    while (br.pos < n && data[br.pos] == 0xFF) ++br.pos;
                                    if (br.pos < n) ++br.pos;
                                }
                                for (int c = 0; c < ncomp; ++c) comps[c].dc = 0;
                            }
                            for (int si = 0; si < static_cast<int>(scan.size()); ++si) {
                                JComp &c = comps[scan[static_cast<size_t>(si)]];
                                for (int bv = 0; bv < c.v; ++bv) {
                                    for (int bh = 0; bh < c.h; ++bh) {
                                        int blk[64] = {};
                                        int sym = 0;
                                        if (!jhuff(br, huff[0][c.td], sym)) {
                                            err = "image: JPEG DC decode failed";
                                            return false;
                                        }
                                        c.dc += br.receive(sym);
                                        blk[0] = c.dc;
                                        int k = 1;
                                        while (k < 64) {
                                            if (!jhuff(br, huff[1][c.ta], sym)) {
                                                err = "image: JPEG AC decode failed";
                                                return false;
                                            }
                                            const int run = sym >> 4, size = sym & 0x0F;
                                            if (size == 0) {
                                                if (run == 15) {
                                                    k += 16;
                                                    continue;
                                                }
                                                break;
                                            }
                                            k += run;
                                            if (k >= 64) break;
                                            blk[zig[k]] = br.receive(size);
                                            ++k;
                                        }
                                        for (int i = 0; i < 64; ++i) blk[i] *= quant[c.tq][i];
                                        idct8(blk,
                                              c.plane.data() +
                                                      (static_cast<size_t>(my * c.v + bv) * 8) * c.pw +
                                                      static_cast<size_t>(mx * c.h + bh) * 8,
                                              c.pw);
                                    }
                                }
                            }
                            ++mcuCount;
                        }
                    }
                    rgb.resize(static_cast<size_t>(W) * H * 3);
                    for (uint32_t y = 0; y < H; ++y) {
                        for (uint32_t x = 0; x < W; ++x) {
                            const size_t di = (static_cast<size_t>(y) * W + x) * 3;
                            auto sample = [&](const JComp &c) -> int {
                                const int sx = static_cast<int>(x) * c.h / Hmax;
                                const int sy = static_cast<int>(y) * c.v / Vmax;
                                return c.plane[static_cast<size_t>(sy) * c.pw + sx];
                            };
                            if (ncomp == 1) {
                                const int Y = sample(comps[0]);
                                rgb[di] = rgb[di + 1] = rgb[di + 2] = static_cast<uint8_t>(Y);
                            } else {
                                const int Y = sample(comps[0]);
                                const int Cb = sample(comps[1]) - 128;
                                const int Cr = sample(comps[2]) - 128;
                                rgb[di] = static_cast<uint8_t>(clamp8(Y + 1.402 * Cr));
                                rgb[di + 1] =
                                        static_cast<uint8_t>(clamp8(Y - 0.344136 * Cb - 0.714136 * Cr));
                                rgb[di + 2] = static_cast<uint8_t>(clamp8(Y + 1.772 * Cb));
                            }
                        }
                    }
                    width = W;
                    height = H;
                    return true;
                }
            }
            err = "image: JPEG has no scan";
            return false;
        }
    }// namespace

    namespace {
        /// Stretch one axis with the reference's OpenCV-style bicubic (a = -0.75),
        /// separable 4-tap filter with the float intermediate kept.
        std::vector<float> resampleAxis(const std::vector<float> &src, uint32_t srcN,
                                        uint32_t dstN, uint32_t lines, uint32_t stride,
                                        uint32_t offset) {
            const double ratio = static_cast<double>(srcN) / static_cast<double>(dstN);
            std::vector<double> wAll(4 * static_cast<size_t>(dstN));
            std::vector<int> iAll(4 * static_cast<size_t>(dstN));
            for (uint32_t d = 0; d < dstN; ++d) {
                const double pos = (static_cast<double>(d) + 0.5) * ratio - 0.5;
                const int base = static_cast<int>(std::floor(pos));
                const double x = pos - base;
                const double y = 1.0 - x;
                constexpr double a = -0.75;
                double w[4];
                w[0] = a * x * y * y;
                w[1] = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
                w[2] = ((a + 2.0) * y - (a + 3.0)) * y * y + 1.0;
                w[3] = 1.0 - w[0] - w[1] - w[2];
                for (int j = 0; j < 4; ++j) {
                    wAll[4 * d + j] = w[j];
                    iAll[4 * d + j] =
                            std::max(0, std::min(base + j - 1, static_cast<int>(srcN) - 1));
                }
            }
            std::vector<float> dst(static_cast<size_t>(lines) * dstN * stride, 0.0f);
            for (uint32_t line = 0; line < lines; ++line) {
                const float *srcLine =
                        src.data() + static_cast<size_t>(line) * srcN * stride + offset;
                float *dstLine = dst.data() + static_cast<size_t>(line) * dstN * stride;
                for (uint32_t d = 0; d < dstN; ++d) {
                    for (uint32_t c = 0; c < stride; ++c) {
                        double sum = 0.0;
                        for (int j = 0; j < 4; ++j)
                            sum += wAll[4 * d + j] *
                                   srcLine[static_cast<size_t>(iAll[4 * d + j]) * stride + c];
                        dstLine[static_cast<size_t>(d) * stride + c] = static_cast<float>(sum);
                    }
                }
            }
            return dst;
        }
    }// namespace

    bool decodeImageFile(const std::string &path, std::vector<uint8_t> &rgb,
                         uint32_t &width, uint32_t &height, std::string &err) {
        err.clear();
        rgb.clear();
        width = 0;
        height = 0;
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            err = "image: cannot read " + path;
            return false;
        }
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
        if (data.size() >= 8 && std::memcmp(data.data(), "\x89PNG\r\n\x1a\n", 8) == 0)
            return decodePNG(data.data(), data.size(), rgb, width, height, err);
        if (data.size() >= 2 && data[0] == 0xFF && data[1] == 0xD8)
            return decodeJPEG(data.data(), data.size(), rgb, width, height, err);
        if (data.size() >= 2 && data[0] == 'P' && (data[1] == '6' || data[1] == '5')) {
            size_t pos = 0;
            auto token = [&](std::string &out) -> bool {
                out.clear();
                for (;;) {
                    while (pos < data.size() &&
                           (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\n' ||
                            data[pos] == '\r' || data[pos] == '\v' || data[pos] == '\f'))
                        ++pos;
                    if (pos < data.size() && data[pos] == '#') {
                        while (pos < data.size() && data[pos] != '\n') ++pos;
                        continue;
                    }
                    break;
                }
                while (pos < data.size() && !(data[pos] == ' ' || data[pos] == '\t' ||
                                              data[pos] == '\n' || data[pos] == '\r' ||
                                              data[pos] == '\v' || data[pos] == '\f'))
                    out.push_back(static_cast<char>(data[pos++]));
                return !out.empty();
            };
            std::string magic, sw, sh, smax;
            if (!token(magic) || !token(sw) || !token(sh) || !token(smax)) {
                err = "image: bad PPM header";
                return false;
            }
            const uint32_t w = static_cast<uint32_t>(std::stoul(sw));
            const uint32_t h = static_cast<uint32_t>(std::stoul(sh));
            const uint32_t maxv = static_cast<uint32_t>(std::stoul(smax));
            if (w == 0 || h == 0 || maxv != 255) {
                err = "image: unsupported PPM geometry";
                return false;
            }
            while (pos < data.size() && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\n' ||
                                         data[pos] == '\r' || data[pos] == '\v' || data[pos] == '\f'))
                ++pos;
            const size_t need = magic == "P6" ? static_cast<size_t>(w) * h * 3
                                              : static_cast<size_t>(w) * h;
            if (pos + need > data.size()) {
                err = "image: PPM data too short";
                return false;
            }
            rgb.resize(static_cast<size_t>(w) * h * 3);
            if (magic == "P6") {
                std::memcpy(rgb.data(), data.data() + pos, need);
            } else {
                for (uint32_t i = 0; i < w * h; ++i) {
                    const uint8_t g = data[pos + i];
                    rgb[static_cast<size_t>(i) * 3] = rgb[static_cast<size_t>(i) * 3 + 1] =
                            rgb[static_cast<size_t>(i) * 3 + 2] = g;
                }
            }
            width = w;
            height = h;
            return true;
        }
        err = "image: unsupported format (in-tree PNG/JPEG decoders pending)";
        return false;
    }

    namespace {
        /// Reference get_aspect_ratio_preserving_size: pick the merged-patch
        /// grid (nph, npw) whose aspect ratio best matches the image, capped at
        /// maxTokens merged tokens. patchHw = patch * merge.
        void museImageGrid(uint32_t imgW, uint32_t imgH, uint32_t patchHw, uint32_t maxTokens,
                           uint32_t &nph, uint32_t &npw) {
            double i_nph = static_cast<double>(imgH) / static_cast<double>(patchHw);
            double i_npw = static_cast<double>(imgW) / static_cast<double>(patchHw);
            const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
            if (i_nph * i_npw > static_cast<double>(maxTokens)) {
                i_nph = std::sqrt(static_cast<double>(maxTokens) / ratio);
                i_npw = i_nph * ratio;
            }
            const int hs[2] = {static_cast<int>(std::floor(i_nph)),
                               static_cast<int>(std::ceil(i_nph))};
            const int ws[2] = {static_cast<int>(std::floor(i_npw)),
                               static_cast<int>(std::ceil(i_npw))};
            const double targetAr = static_cast<double>(imgH) / static_cast<double>(imgW);
            int bestNph = -1;
            int bestNpw = -1;
            double bestD = 0.0;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    const int nphV = hs[a];
                    const int npwV = ws[b];
                    if (nphV < 1 || npwV < 1 || static_cast<uint32_t>(nphV * npwV) > maxTokens)
                        continue;
                    const double d = std::fabs(static_cast<double>(nphV) / npwV - targetAr);
                    const int nTokens = nphV * npwV;
                    if (bestNph < 0 || d < bestD ||
                        (d == bestD && nTokens > bestNph * bestNpw)) {
                        bestNph = nphV;
                        bestNpw = npwV;
                        bestD = d;
                    }
                }
            if (bestNph < 0) {
                bestNph = std::max(1, static_cast<int>(std::lround(i_nph)));
                bestNpw = std::max(1, static_cast<int>(std::lround(i_npw)));
            }
            nph = static_cast<uint32_t>(bestNph);
            npw = static_cast<uint32_t>(bestNpw);
        }
    }// namespace

    bool preprocessMuseImage(const uint8_t *rgb, uint32_t width, uint32_t height,
                             const MuseVisionConfig &config, std::vector<float> &patches,
                             uint32_t &gridWidth, uint32_t &gridHeight,
                             std::vector<uint32_t> &tokens, std::string &err) {
        err.clear();
        patches.clear();
        tokens.clear();
        gridWidth = 0;
        gridHeight = 0;
        if (rgb == nullptr || width == 0 || height == 0) {
            err = "image: empty input";
            return false;
        }
        if (config.imageSize == 0 || config.patchSize == 0 || config.spatialMergeSize == 0 ||
            config.patchTemporal == 0) {
            err = "image: invalid vision geometry";
            return false;
        }
        const uint32_t size = config.imageSize;
        const uint32_t patch = config.patchSize;
        const uint32_t merge = config.spatialMergeSize;
        if (size % patch != 0 || (size / patch) % merge != 0) {
            err = "image: image size must divide by patch and merge";
            return false;
        }
        const uint32_t patchHw = patch * merge;
        const uint32_t maxTokens = (size / patchHw) * (size / patchHw);
        uint32_t nph = 0;
        uint32_t npw = 0;
        museImageGrid(width, height, patchHw, maxTokens, nph, npw);
        const uint32_t gw = npw * merge;
        const uint32_t gh = nph * merge;
        const uint32_t targetW = gw * patch;
        const uint32_t targetH = gh * patch;
        const uint32_t merged = nph * npw;

        // Stretch to the aspect-preserving target: rows then columns.
        std::vector<float> src(static_cast<size_t>(width) * height * 3);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(rgb[i]);
        const std::vector<float> rows = resampleAxis(src, height, targetH, width, 3, 0);
        std::vector<float> transposed(static_cast<size_t>(targetH) * width * 3);
        for (uint32_t y = 0; y < targetH; ++y)
            for (uint32_t x = 0; x < width; ++x)
                for (uint32_t c = 0; c < 3; ++c)
                    transposed[(static_cast<size_t>(y) * width + x) * 3 + c] =
                            rows[(static_cast<size_t>(x) * targetH + y) * 3 + c];
        const std::vector<float> cols = resampleAxis(transposed, width, targetW, targetH, 3, 0);
        std::vector<float> resized(static_cast<size_t>(targetH) * targetW * 3);
        for (uint32_t y = 0; y < targetH; ++y)
            for (uint32_t x = 0; x < targetW; ++x)
                for (uint32_t c = 0; c < 3; ++c)
                    resized[(static_cast<size_t>(y) * targetW + x) * 3 + c] =
                            cols[(static_cast<size_t>(y) * targetW + x) * 3 + c];

        const uint32_t frames = config.patchTemporal;
        patches.resize(static_cast<size_t>(frames) * gh * gw * 3 * patch * patch);
        size_t out = 0;
        for (uint32_t t = 0; t < frames; ++t) {
            for (uint32_t gy = 0; gy < gh; ++gy) {
                for (uint32_t gx = 0; gx < gw; ++gx) {
                    for (uint32_t c = 0; c < 3; ++c) {
                        const float mean = config.imageMean[c];
                        const float std = config.imageStd[c];
                        for (uint32_t py = 0; py < patch; ++py) {
                            const size_t sy = static_cast<size_t>(gy) * patch + py;
                            for (uint32_t px = 0; px < patch; ++px) {
                                const size_t sx = static_cast<size_t>(gx) * patch + px;
                                const float v = resized[(sy * targetW + sx) * 3 + c] / 255.0f;
                                patches[out++] = (v - mean) / std;
                            }
                        }
                    }
                }
            }
        }
        gridWidth = gw;
        gridHeight = gh;
        tokens.reserve(merged + 2);
        tokens.push_back(kImageStartToken);
        for (uint32_t i = 0; i < merged; ++i) tokens.push_back(config.imageTokenId);
        tokens.push_back(kImageEndToken);
        return true;
    }

    bool preprocessMuseVideo(const std::vector<std::vector<uint8_t>> &frames, uint32_t width,
                             uint32_t height, const MuseVisionConfig &config,
                             std::vector<float> &patches, uint32_t &gridWidth, uint32_t &gridHeight,
                             std::vector<uint32_t> &tokens, std::vector<std::string> &timestamps,
                             std::string &err) {
        err.clear();
        patches.clear();
        tokens.clear();
        timestamps.clear();
        gridWidth = 0;
        gridHeight = 0;
        if (frames.empty() || width == 0 || height == 0 || config.patchSize == 0 ||
            config.patchTemporal != 2 || config.spatialMergeSize != 2) {
            err = "video: invalid input or geometry";
            return false;
        }
        const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(frames.size()), 600);
        const uint32_t groups = count / 2;
        if (groups == 0) {
            err = "video: need at least 2 frames";
            return false;
        }
        // Reference preprocess_video_frame: resize each frame to the
        // aspect-preserving grid in units of patch*merge*2 (56 px), capped at
        // video_max_frame_tokens, then 2x2 average-pool before patchify.
        const uint32_t patchHw = config.patchSize * config.spatialMergeSize * 2;
        uint32_t nph = 0;
        uint32_t npw = 0;
        museImageGrid(width, height, patchHw, config.videoMaxFrameTokens, nph, npw);
        const uint32_t targetW = npw * patchHw;
        const uint32_t targetH = nph * patchHw;
        const uint32_t gw = targetW / (2 * config.patchSize);
        const uint32_t gh = targetH / (2 * config.patchSize);
        const uint32_t patch = config.patchSize;
        patches.resize(static_cast<size_t>(groups) * 2 * gh * gw * 3 * patch * patch);
        size_t out = 0;
        std::vector<float> src;
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t t = 0; t < 2; ++t) {
                const auto &frame = frames[g * 2 + t];
                if (frame.size() < static_cast<size_t>(width) * height * 3) {
                    err = "video: frame too small";
                    return false;
                }
                src.resize(static_cast<size_t>(width) * height * 3);
                for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(frame[i]);
                const std::vector<float> rows = resampleAxis(src, height, targetH, width, 3, 0);
                std::vector<float> transposed(static_cast<size_t>(targetH) * width * 3);
                for (uint32_t y = 0; y < targetH; ++y)
                    for (uint32_t x = 0; x < width; ++x)
                        for (uint32_t c = 0; c < 3; ++c)
                            transposed[(static_cast<size_t>(y) * width + x) * 3 + c] =
                                    rows[(static_cast<size_t>(x) * targetH + y) * 3 + c];
                const std::vector<float> cols =
                        resampleAxis(transposed, width, targetW, targetH, 3, 0);
                std::vector<float> resized(static_cast<size_t>(targetH) * targetW * 3);
                for (uint32_t y = 0; y < targetH; ++y)
                    for (uint32_t x = 0; x < targetW; ++x)
                        for (uint32_t c = 0; c < 3; ++c)
                            resized[(static_cast<size_t>(y) * targetW + x) * 3 + c] =
                                    cols[(static_cast<size_t>(y) * targetW + x) * 3 + c];
                for (uint32_t gy = 0; gy < gh; ++gy)
                    for (uint32_t gx = 0; gx < gw; ++gx)
                        for (uint32_t c = 0; c < 3; ++c)
                            for (uint32_t py = 0; py < patch; ++py)
                                for (uint32_t px = 0; px < patch; ++px) {
                                    const uint32_t px0 = (gx * patch + px) * 2;
                                    const uint32_t py0 = (gy * patch + py) * 2;
                                    double sum = 0.0;
                                    for (uint32_t dy = 0; dy < 2; ++dy)
                                        for (uint32_t dx = 0; dx < 2; ++dx)
                                            sum += resized[((py0 + dy) * targetW + (px0 + dx)) * 3 + c];
                                    const float v = static_cast<float>(sum / 4.0 / 255.0);
                                    patches[out++] = (v - config.imageMean[c]) / config.imageStd[c];
                                }
            }
        }
        gridWidth = gw;
        gridHeight = gh;
        const uint32_t merged =
                (gw / config.spatialMergeSize) * (gh / config.spatialMergeSize);
        tokens.push_back(kVideoStartToken);
        for (uint32_t g = 0; g < groups; ++g) {
            if (g != 0) tokens.push_back(kVideoFrameSeparator);
            for (uint32_t i = 0; i < merged; ++i) tokens.push_back(config.videoTokenId);
        }
        tokens.push_back(kVideoEndToken);
        for (uint32_t g = 0; g < groups; ++g) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "Time: %.1fs", static_cast<double>(g));
            timestamps.emplace_back(buf);
        }
        return true;
    }

}// namespace tinycoder::musevision
