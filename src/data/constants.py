"""Frozen dataset facts.

These lists are transcribed from the canonical repositories and are asserted
against the downloaded directories by ``tests/test_dataset_integrity.py``. They
exist so that label logic can be unit-tested without the (gitignored) image data
present.

Sources
-------
PlantVillage : https://github.com/spMohanty/PlantVillage-Dataset (branch ``master``)
               ``raw/{color,grayscale,segmented}/``, CC-BY-SA 3.0.
PlantDoc     : https://github.com/pratikkayal/PlantDoc-Dataset (branch ``master``)
               the *cropped* classification set, CC-BY 4.0.
"""

from typing import Final

#: The 38 PlantVillage class directories, identical across all three variants.
PLANTVILLAGE_CLASSES: Final[tuple[str, ...]] = (
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
)

#: The 28 PlantDoc class directories. The paper says 27; the repository ships 28.
PLANTDOC_CLASSES: Final[tuple[str, ...]] = (
    "Apple Scab Leaf",
    "Apple leaf",
    "Apple rust leaf",
    "Bell_pepper leaf",
    "Bell_pepper leaf spot",
    "Blueberry leaf",
    "Cherry leaf",
    "Corn Gray leaf spot",
    "Corn leaf blight",
    "Corn rust leaf",
    "Peach leaf",
    "Potato leaf early blight",
    "Potato leaf late blight",
    "Raspberry leaf",
    "Soyabean leaf",
    "Squash Powdery mildew leaf",
    "Strawberry leaf",
    "Tomato Early blight leaf",
    "Tomato Septoria leaf spot",
    "Tomato leaf",
    "Tomato leaf bacterial spot",
    "Tomato leaf late blight",
    "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus",
    "Tomato mold leaf",
    "Tomato two spotted spider mites leaf",
    "grape leaf",
    "grape leaf black rot",
)

#: Suffix the segmented variant appends to every stem, e.g.
#: ``<uuid>___RS_HL 1864.JPG`` -> ``<uuid>___RS_HL 1864_final_masked.jpg``.
SEGMENTED_SUFFIX: Final[str] = "_final_masked"

# ---------------------------------------------------------------- known quirks
#
# Found while verifying the download, all confirmed against the repositories.
# They are recorded here rather than patched over, because each one changes a
# count that ends up in a results table.

#: The two variants are not consistently named. Every file in this class lacks
#: the ``<uuid>___`` prefix on the color side while carrying it on the segmented
#: side, so a whole-stem join fails for all 1,192 of its images. The join falls
#: back to the post-``___`` source-photo suffix, which resolves it.
CLASS_WITH_PREFIXLESS_COLOR_FILES: Final[str] = "Corn_(maize)___Common_rust_"

#: One segmented image has no color counterpart, which is why the two variants
#: differ by exactly one file. It is excluded from the index.
SEGMENTED_ONLY_ORPHAN: Final[str] = (
    "Grape___Esca_(Black_Measles)/7e1fd9b9-1fd9-4f98-93f5-8cf9ebc60dd9___FAM_B.Msls 4430"
)

#: Counts as they exist in the repositories.
EXPECTED_PLANTVILLAGE_COLOR_IMAGES: Final[int] = 54_305  # the canonical 54,306 minus the orphan
EXPECTED_PLANTVILLAGE_SEGMENTED_IMAGES: Final[int] = 54_306
#: Repository count. The paper claims 2,598. Six of these share a filename with
#: another file up to case, so a case-insensitive filesystem (macOS APFS by
#: default) silently keeps only one of each pair unless they are recovered; see
#: ``scripts/fetch_data.py``.
EXPECTED_PLANTDOC_IMAGES: Final[int] = 2_578
N_PLANTDOC_CASE_COLLISIONS: Final[int] = 6
