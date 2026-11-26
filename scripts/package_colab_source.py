"""
Create a clean, lightweight project source package for Google Colab.
Excludes large dataset zips, local venv, cache directories, and runs.
"""

import os
import zipfile
import time

def main():
    root = os.path.abspath('.')
    out_zip = os.path.join(root, 'AI_CCTV_Person_Detection_colab_source.zip')

    if os.path.exists(out_zip):
        os.remove(out_zip)

    include_dirs = ['configs', 'scripts', 'notebooks', 'tests', 'docs', os.path.join('datasets', 'clean_splits', 'manifests')]
    include_files = ['requirements.txt', 'README.md']

    exclude_patterns = [
        '.venv', '__pycache__', '.test_tmp', '.git',
        'drive_staging', 'CCTV persons.v1i.yolov11.zip',
        '.pyc', 'runs', '.pytest_cache', 'yolo11n.pt'
    ]

    print(f"Creating clean project source package: {os.path.basename(out_zip)}...")
    total_files = 0

    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        # Include root files
        for f in include_files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                z.write(fp, arcname=f)
                total_files += 1

        # Include specific directories
        for d in include_dirs:
            dp = os.path.join(root, d)
            if not os.path.exists(dp):
                continue
            for r, dirs, files in os.walk(dp):
                dirs[:] = [sub for sub in dirs if not any(ex in sub for ex in exclude_patterns)]
                for f in files:
                    if any(ex in f for ex in exclude_patterns):
                        continue
                    full_p = os.path.join(r, f)
                    rel_p = os.path.relpath(full_p, root)
                    z.write(full_p, arcname=rel_p.replace('\\', '/'))
                    total_files += 1

    size_mb = os.path.getsize(out_zip) / (1024**2)
    print(f"Package created successfully!")
    print(f"  Archive: {out_zip}")
    print(f"  Total files packaged: {total_files}")
    print(f"  Size: {size_mb:.2f} MB")

if __name__ == '__main__':
    main()
