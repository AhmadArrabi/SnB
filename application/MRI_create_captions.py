import json
import re
import os

def process_mri_modalities(caption, modalities):
    """
    Applies the modality swapping rules to a caption.
    Smartly handles attached suffixes like T2MRI, T1w, or PDWI.
    """
    modified_captions = []
    caption = caption.replace("\n", "")
    
    # This captures common radiology suffixes attached directly to the modality
    suffix_pattern = r'(MRI|MR|W|WI)?\b'
    
    found_modality = None
    for mod in modalities:
        # Search for the modality + the optional suffix
        if re.search(r'\b' + mod + suffix_pattern, caption, re.IGNORECASE):
            found_modality = mod
            break # Lock in the first one we find as our "pivot" word
            
    if found_modality:
        modified_captions.append(caption)
        
        other_modalities = [m for m in modalities if m != found_modality]
        for target in other_modalities:
            new_caption = re.sub(
                r'\b' + found_modality + suffix_pattern, 
                target + r'\1', 
                caption, 
                flags=re.IGNORECASE
            )
            modified_captions.append(new_caption)
    else:
        for target in modalities:
            clean_cap = caption.rstrip('.')
            modified_captions.append(f"{clean_cap}; {target}.")
            
    return modified_captions

def main():
    registry_path = "data/roco_filtered/metadata.json"
    registry_path_write = "data/roco_filtered/metadata_processed.json"
    
    if not os.path.exists(registry_path):
        print(f"Error: Could not find {registry_path}.")
        return

    with open(registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)

    print(f"Loaded {len(registry)} items from registry. Generating prompts...")
    
    update_count = 0

    for item in registry:
        cat = item.get("category")
        original = item.get("original_caption", "")
        
        # Category 1a: Brain
        if cat == "1a_brain_T1_T2_FLAIR_DWI_mri": 
            item["modified_captions"] = process_mri_modalities(original, ["T1", "T2", "FLAIR", "DWI"])
            update_count += 1
            
        # Category 1b: Hip, Shoulder, Elbow
        elif cat == "1b_hip_shoulder_elbow_T1_T2_PD_mri":
            item["modified_captions"] = process_mri_modalities(original, ["T1", "T2", "PD"])
            update_count += 1
            
        # Category 1c: Spine
        elif cat == "1c_spine_T1_T2":
            item["modified_captions"] = process_mri_modalities(original, ["T1", "T2"])
            update_count += 1

    # Save the updated registry back to disk
    with open(registry_path_write, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=4)

    print("\n=========================================")
    print("Prompt Generation Complete!")
    print(f" - Successfully updated {update_count} MRI entries with 'modified_captions' arrays.")
    print("=========================================")

if __name__ == "__main__":
    main()