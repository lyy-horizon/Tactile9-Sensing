"""Build with installed Clang/LLD; vendor sources are included, no downloads."""
from pathlib import Path
import argparse, subprocess, hashlib, json, struct
from concurrent.futures import ThreadPoolExecutor

p=argparse.ArgumentParser()
p.add_argument('--llvm', default=r'C:\Program Files\LLVM\bin')
args=p.parse_args()
root=Path(__file__).resolve().parent
llvm=Path(args.llvm)
out=root/'build'; out.mkdir(exist_ok=True)
includes=['Inc','vendor/HAL/Inc','vendor/HAL/Inc/Legacy','vendor/CMSIS/Core','vendor/CMSIS/Device','vendor/USB/Core/Inc','vendor/USB/Class/CDC/Inc']
sources=sorted((root/'Src').glob('*.c')) + sorted((root/'vendor/HAL/Src').glob('*.c')) + [root/'vendor/USB/Core/Src'/name for name in ['usbd_core.c','usbd_ctlreq.c','usbd_ioreq.c']] + [root/'vendor/USB/Class/CDC/Src/usbd_cdc.c',root/'Src/startup.s']
flags=['--target=arm-none-eabi','-mcpu=cortex-m3','-mthumb','-mfloat-abi=soft','-Os','-g3','-ffunction-sections','-fdata-sections','-ffreestanding','-fno-builtin','-fno-common','-DSTM32F103xB','-DUSE_HAL_DRIVER','-DHSE_VALUE=8000000U']
for folder in includes: flags += ['-I',str(root/folder)]
def compile_one(src):
    obj=out/('_'.join(src.relative_to(root).parts)+'.o')
    extra=['-std=c11','-Wall','-Wextra','-Wno-unused-parameter'] if src.suffix=='.c' else ['-Wno-unused-command-line-argument']
    if 'vendor' in src.parts: extra+=['-Wno-parentheses-equality']
    r=subprocess.run([str(llvm/'clang.exe'),*flags,*extra,'-c',str(src),'-o',str(obj)],capture_output=True,text=True)
    return obj,r
with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(compile_one,sources))
for obj,r in results:
    if r.stdout or r.stderr: print(r.stdout+r.stderr)
if any(r.returncode for _,r in results): raise SystemExit('Compilation failed')
elf=out/'tactile9_usb.elf'
subprocess.run([str(llvm/'ld.lld.exe'),'-T',str(root/'linker.ld'),'--gc-sections','--fatal-warnings','-Map='+str(out/'tactile9_usb.map'),'-o',str(elf),*[str(o) for o,_ in results]],check=True)
for kind,ext in [('ihex','hex'),('binary','bin')]:
    subprocess.run([str(llvm/'llvm-objcopy.exe'),'-O',kind,str(elf),str(out/f'tactile9_usb.{ext}')],check=True)
subprocess.run([str(llvm/'llvm-size.exe'),str(elf)],check=True)
data=(out/'tactile9_usb.bin').read_bytes()
stack,reset=struct.unpack_from('<II',data)
assert stack==0x20005000 and reset&1 and 0x08000000<=reset<0x08010000
assert len(data)<=65536
report={'flash_image_bytes':len(data),'initial_stack':hex(stack),'reset_vector':hex(reset),'sha256':hashlib.sha256(data).hexdigest(),'hardware_tested':False,'compiler':subprocess.check_output([str(llvm/'clang.exe'),'--version'],text=True).splitlines()[0]}
(out/'build_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
