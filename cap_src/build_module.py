"""Build an A7R3A kernel module (.ko) with Zig 0.13 (clang + ld.lld -r),
neutralize ARM exidx sections afterwards, and print a structural summary.
"""
import hashlib, os, struct, subprocess, sys
from pathlib import Path

ZIG = os.environ.get(
    "A7R3A_ZIG",
    r"E:\Agent\a7r3a-research\tools\zig-windows-x86_64-0.13.0\zig.exe",
)
D = Path(__file__).resolve().parent

CFLAGS = ['--target=arm-freestanding-eabi', '-mcpu=arm926ej_s', '-marm', '-mfloat-abi=soft',
          '-Os', '-ffreestanding', '-fno-builtin', '-fno-pic', '-fno-stack-protector',
          '-fno-unwind-tables', '-fno-asynchronous-unwind-tables', '-Wall', '-Wextra', '-Werror',
          '-Wno-unused-parameter']

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("CMD FAILED:", cmd)
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(1)
    return r

def strip_exidx(path):
    b = bytearray(open(path, 'rb').read())
    e_shoff, = struct.unpack_from('<I', b, 32)
    es, = struct.unpack_from('<H', b, 46)
    n, = struct.unpack_from('<H', b, 48)
    xs, = struct.unpack_from('<H', b, 50)
    def sh(i): return list(struct.unpack_from('<10I', b, e_shoff + i * es))
    strtab = sh(xs)[4]
    def nm(i):
        s = strtab + sh(i)[0]; e = b.find(b'\0', s); return bytes(b[s:e]).decode('latin1')
    T = {'.ARM.exidx', '.rel.ARM.exidx', '.ARM.extab', '.rel.ARM.extab'}
    rem = []
    for i in range(n):
        name = nm(i)
        if name in T:
            rem.append(name)
            struct.pack_into('<10I', b, e_shoff + i * es, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    open(path, 'wb').write(b)
    return rem

def build(name):
    c = D / f'{name}.c'; s = D / f'meta_{name}.S'; ko = D / f'{name}.ko'
    obj = D / f'{name}.o'; mobj = D / f'meta_{name}.o'
    run([ZIG, 'cc', *CFLAGS, '-c', str(c), '-o', str(obj)])
    run([ZIG, 'cc', '--target=arm-freestanding-eabi', '-mcpu=arm926ej_s', '-marm', '-mfloat-abi=soft',
         '-c', str(s), '-o', str(mobj)])
    run([ZIG, 'ld.lld', '-r', '-o', str(ko), str(obj), str(mobj)])
    rem = strip_exidx(ko)
    data = ko.read_bytes()
    print(f'[+] {name}: built {len(data)} B sha256={hashlib.sha256(data).hexdigest()}')
    print(f'    neutralized: {rem}')
    # summary via pyelftools (optional: the build itself only needs Zig)
    try:
        from elftools.elf.elffile import ELFFile
    except ImportError:
        pylib = os.environ.get("A7R3A_PYLIB", r"E:\Agent\wb-research\pylibs")
        if pylib and pylib not in sys.path:
            sys.path.insert(0, pylib)
        try:
            from elftools.elf.elffile import ELFFile
        except ImportError:
            ELFFile = None
    if ELFFile is None:
        print('    (pyelftools not available; skipped ELF structural summary)')
        return
    elf = ELFFile(open(ko, 'rb'))
    rt = set(); und = set()
    for sec in elf.iter_sections():
        if sec['sh_type'] in ('SHT_REL', 'SHT_RELA'):
            for rel in sec.iter_relocations(): rt.add(rel['r_info_type'])
    for sym in elf.get_section_by_name('.symtab').iter_symbols():
        if sym['st_shndx'] == 'SHN_UNDEF' and sym.name: und.add(sym.name)
    print('    reloc types', sorted(rt), 'undef', sorted(und))

if __name__ == '__main__':
    for nm in sys.argv[1:]:
        build(nm)
