"""Patch one expert-count word in a GLM-5.3-Flash (`glm5-next`) GGUF metadata.

    python scripts/glm5_patch_expert_count.py in.gguf out.gguf \
        --key glm5-next.expert_used_count --value 8

The file is copied and the u32/i32/u64/i64 metadata value is rewritten in
place; the encoded value has a fixed size, so the tensor data and every offset
stay untouched.  This is how the 288-expert parity oracle is widened to the real
top-8 selection without regenerating a 10 GB file:

    python scripts/glm5_patch_expert_count.py /tmp/tiny-glm5-r8e288.gguf \
        /tmp/tiny-glm5-r8e288-t8.gguf \
        --key glm5-next.expert_used_count --value 8

The default key/value reproduce exactly that file.  Tensor types and payload
are not changed, so the patched file is only a test oracle.
"""
import argparse
import struct
import sys

_VALUE_SIZE = {4: 4, 5: 4, 10: 8, 11: 8}
_VALUE_FMT = {4: "I", 5: "i", 10: "Q", 11: "q"}
_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]


def _read_string(f):
    n = _read(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def _skip_value(f, value_type):
    if value_type == 8:  # string
        _read_string(f)
        return
    if value_type == 9:  # array
        elem_type = _read(f, "I")
        count = _read(f, "Q")
        for _ in range(count):
            if elem_type == 8:
                _read_string(f)
            else:
                f.read(_SCALAR_SIZE[elem_type])
        return
    f.read(_SCALAR_SIZE[value_type])


def patch(src, dst, key, value):
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        magic = fin.read(4)
        if magic != b"GGUF":
            raise SystemExit("%s is not a GGUF file" % src)
        rest = fin.read(4 + 8 + 8)  # version, n_tensors, n_kv
        fout.write(magic + rest)
        _, _, n_kv = struct.unpack("<IQQ", rest)
        patched = False
        for _ in range(n_kv):
            name = _read_string(fin)
            value_type = _read(fin, "I")
            fout.write(struct.pack("<Q", len(name)) + name.encode())
            fout.write(struct.pack("<I", value_type))
            if name == key:
                fmt = _VALUE_FMT.get(value_type)
                if fmt is None:
                    raise SystemExit("key %s has non-integer type %d"
                                     % (key, value_type))
                old = _read(fin, fmt)
                fout.write(struct.pack("<" + fmt, value))
                patched = True
                print("%s: %d -> %d (type %d)" % (key, old, value, value_type))
            else:
                # Copy the value verbatim: read it and re-encode the same bytes.
                start = fin.tell()
                _skip_value(fin, value_type)
                end = fin.tell()
                fin.seek(start)
                fout.write(fin.read(end - start))
        if not patched:
            raise SystemExit("metadata key %s not found" % key)
        # The tensor info table and the tensor data are byte-identical; the
        # value width did not change, so no offset moved.
        while True:
            chunk = fin.read(1 << 20)
            if not chunk:
                break
            fout.write(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--key", default="glm5-next.expert_used_count")
    parser.add_argument("--value", type=int, default=8)
    args = parser.parse_args()
    patch(args.input, args.output, args.key, args.value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
