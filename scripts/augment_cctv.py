import argparse, random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

ROOT=Path(__file__).resolve().parents[1]/"datasets/processed"
RESOLUTIONS=((1920,1080),(1280,720),(640,480),(640,360),(320,240),(256,144))

def main():
    p=argparse.ArgumentParser(description="Generate train-only CCTV degradation variants")
    p.add_argument("--seed",type=int,default=42); p.add_argument("--per-image",type=int,default=1)
    a=p.parse_args(); rng=random.Random(a.seed); src=ROOT/"images/train"; made=0
    for image in src.rglob("*"):
        if image.suffix.lower() not in {".jpg",".jpeg",".png"}: continue
        if "_cctv" in image.stem: continue
        rel=image.relative_to(src); label=ROOT/"labels/train"/rel.with_suffix(".txt")
        if not label.exists(): continue
        for n in range(a.per_image):
            out=image.with_name(f"{image.stem}_cctv{n}.jpg")
            if out.exists(): continue
            with Image.open(image) as original:
                im=original.convert("RGB"); w,h=im.size; tw,th=rng.choice(RESOLUTIONS)
                scale=min(tw/w,th/h,1); small=(max(1,round(w*scale)),max(1,round(h*scale)))
                im=im.resize(small,Image.Resampling.BILINEAR).resize((w,h),Image.Resampling.BILINEAR)
                effect=rng.choice(("gaussian","motion","jpeg","noise","low_light","overexposure","contrast"))
                if effect=="gaussian": im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.4,1.5)))
                elif effect=="motion": im=im.filter(ImageFilter.Kernel((3,3),[0,0,0,1/3,1/3,1/3,0,0,0],scale=1))
                elif effect=="low_light": im=ImageEnhance.Brightness(im).enhance(rng.uniform(.3,.65))
                elif effect=="overexposure": im=ImageEnhance.Brightness(im).enhance(rng.uniform(1.3,1.8))
                elif effect=="contrast": im=ImageEnhance.Contrast(im).enhance(rng.uniform(.5,1.7))
                elif effect=="noise":
                    import numpy as np
                    arr=np.asarray(im).astype(np.int16); noise=np.random.default_rng(rng.randrange(2**32)).normal(0,12,arr.shape)
                    im=Image.fromarray((arr+noise).clip(0,255).astype("uint8"))
                im.save(out,"JPEG",quality=rng.randint(35,75),optimize=True)
            dst=ROOT/"labels/train"/out.relative_to(src).with_suffix(".txt"); dst.parent.mkdir(parents=True,exist_ok=True); dst.write_text(label.read_text(encoding="utf-8"),encoding="utf-8"); made+=1
    print(f"Added {made} degraded training images; originals and val/test are unchanged.")

if __name__=="__main__": main()
