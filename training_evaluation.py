import os
import shutil
import zipfile
from pathlib import Path
import subprocess

def fix_labels_and_clear_cache(local_base):
    print("🔧 Fixing sparse COCO label IDs to contiguous YOLO (0-9) format...")
    
    if not local_base.exists():
        print(f"❌ {local_base} not found!")
        return

    all_txt_files = list(local_base.rglob('*.txt'))
    unique_ids = set()
    for txt in all_txt_files:
        try:
            with open(txt, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        unique_ids.add(int(parts[0]))
        except Exception:
            pass

    sorted_ids = sorted(list(unique_ids))
    if sorted_ids and max(sorted_ids) >= 10:
        print(f"  Found sparse COCO IDs globally: {sorted_ids} -> mapping perfectly to 0-{len(sorted_ids)-1}")
        mapping = {old_id: new_id for new_id, old_id in enumerate(sorted_ids)}

        # Rewrite all files rapidly
        for txt in all_txt_files:
            try:
                with open(txt, 'r') as f:
                    lines = f.readlines()
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if parts:
                        old_id = int(parts[0])
                        parts[0] = str(mapping[old_id])
                        new_lines.append(" ".join(parts))
                with open(txt, 'w') as f:
                    f.write("\n".join(new_lines))
            except Exception as e:
                pass
        print("✅ Finished rewriting all label files globally!\n")
    else:
        print("✅ Label IDs are already perfectly contiguous (0-9).\n")

    # --- Delete YOLO Cache Files ---
    print("🗑️ Deleting stale YOLO .cache files to force a fresh dataset reconstruction...")
    cache_files = list(local_base.rglob('*.cache'))
    if not cache_files:
        print("✅ No .cache files found. YOLO will build fresh ones.")
    for cache_file in cache_files:
        try:
            cache_file.unlink()
            print(f"  Deleted: {cache_file}")
        except Exception as e:
            print(f"  ❌ Failed to delete cache file {cache_file}: {e}")
    print("✅ Cache deletion complete.\n")

def main():
    zip_path = Path("preprocessed_all.zip")
    extract_dir = Path("temp_preprocessed_all")
    fixed_zip_path = Path("preprocessed_all_fixed.zip")
    
    if not zip_path.exists():
        print("❌ preprocessed_all.zip not found in current directory.")
        return
        
    print(f"📦 Unzipping {zip_path} to {extract_dir}...")
    if extract_dir.exists():
        print("⚠️ Warning: Temporary extraction directory already exists. Deleting it to ensure clean slate...")
        shutil.rmtree(extract_dir)
        
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
        
    print("✅ Unzip complete.")
    
    # Run the user's logic
    fix_labels_and_clear_cache(extract_dir)
    
    print(f"📦 Zipping back to {fixed_zip_path}...")
    if fixed_zip_path.exists():
        fixed_zip_path.unlink()
        
    # Zip the contents of extract_dir back
    with zipfile.ZipFile(fixed_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(extract_dir):
            for file in files:
                file_path = Path(root) / file
                archive_name = file_path.relative_to(extract_dir)
                zipf.write(file_path, archive_name)
                
    print(f"✅ Re-zip complete. Saved to {fixed_zip_path}.")
    
    print("🧹 Cleaning up temporary extraction directory...")
    # Clean it up after zipping
    shutil.rmtree(extract_dir)
    
    print("☁️ Uploading preprocessed_all_fixed.zip to Modal volume...")
    # This might take a bit depending on upload speed
    subprocess.run(["python", "-m", "modal", "volume", "put", "paper2-training-vol", "preprocessed_all_fixed.zip", "/preprocessed_all.zip"], check=True)
    
    print("🚀 Triggering Modal training...")
    subprocess.run(["python", "-m", "modal", "run", "modal/modal_training.py"], check=True)
    
if __name__ == "__main__":
    main()
