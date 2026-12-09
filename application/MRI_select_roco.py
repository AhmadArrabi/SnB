"""
Script to filter the ROCO-Radiology dataset based on specific categories and rules. 
The script loads the dataset and saves the filtered images into category-specific directories
and generates a metadata JSON file with details of the saved images.
"""
import os
import json
from datasets import load_dataset
from tqdm import tqdm

def create_dirs(base_path, categories):
    for cat in categories:
        os.makedirs(os.path.join(base_path, cat), exist_ok=True)

def main():
    print("Loading ROCO-Radiology dataset...")
    # Loading without streaming
    dataset = load_dataset("eltorio/ROCO-radiology", split="test", streaming=True)

    output_dir = "./data/roco_filtered"
    
    # The Intersection Rule Engine
    categories = {
        "1a_brain_T1_T2_FLAIR_DWI_mri": {
            "rules": [["brain", "cerebral"], ["t1", "t2", "flair", "dwi", "mri", "magnetic resonance"]],
            "count": 0
        },
        "1b_hip_shoulder_elbow_T1_T2_PD_mri": {
            "rules": [["shoulder", "humeral", "elbow", "hip", "pelvis", "pelvic"], ["mri", "proton density", "pd", "t1", "t2"]],
            "count": 0
        },
        "1c_spine_T1_T2": {
            "rules": [["spine", "spinal"], ["sagittal", "axial"], ["t1", "t2", "mri"]],
            "count": 0
        },
        "1d_liver_kidney_T1_T2": {
            "rules": [["liver", "kidney"], ["t1", "t2", "mri"]],
            "count": 0
        },
        "2_spine_catheter": {
            "rules": [["fluoro", "fluoroscopy", "fluoroscopic"], ["catheter", "guidewire", "wire"]],
            "count": 0
        },
        "3_skull_X_ray": {
            "rules": [["skull", "cranial", "calvarium"], ["xray", "x ray", "x-ray", "X-ray", "X ray"]],
            "count": 0
        },
        "4_angiogram_lesion": {
            "rules": [["angiogram", "angiography", "dsa", "angiographic"], ["lesion", "aneurysm", "stenosis", "occlusion", "thrombus"]],
            "count": 0
        },
        "5_chest_Xray": {
            "rules": [["chest"], ["xray", "x ray", "x-ray", "X-ray", "X ray"]],
            "count": 0
        }
    }
    
    create_dirs(output_dir, categories.keys())
    
    max_per_category = 500000
    registry = [] 
    
    print("Beginning simple substring intersection extraction...")

    for i, item in enumerate(tqdm(dataset, desc="Scanning ROCO")):
        if all(data["count"] >= max_per_category for data in categories.values()):
            print("\nQuota reached for all strict categories. Stopping extraction.")
            break

        caption = item.get("caption", "").lower()
        image = item.get("image", None)
        
        roco_id = item.get("image_id", "unknown_id")
        filename = f"{roco_id}.png"

        if not image or not caption:
            continue

        for cat_name, cat_data in categories.items():
            if cat_data["count"] >= max_per_category:
                continue
            
            matches_all_rules = True
            for rule_list in cat_data["rules"]:
                # If no word in this specific rule_list is found in the caption, it fails
                if not any(kw in caption for kw in rule_list):
                    matches_all_rules = False
                    break 

            if matches_all_rules:
                try:
                    # Save physical image
                    image_path = os.path.join(output_dir, cat_name, filename)
                    image.save(image_path)
                    
                    registry.append({
                        "filename": filename,
                        "category": cat_name,
                        "relative_path": f"{cat_name}/{filename}",
                        "original_caption": item.get("caption", "")
                    })
                    
                    cat_data["count"] += 1
                    break 
                    
                except Exception:
                    pass 

    registry_path = os.path.join(output_dir, "metadata.json")
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=4)

    print("\n=========================================")
    print("Extraction Complete! Candidates found:")
    for cat_name, cat_data in categories.items():
        print(f" - {cat_name}: {cat_data['count']} images.")
    print(f"\nImages and single metadata.json saved to: {output_dir}")
    print("=========================================")

if __name__ == "__main__":
    main()