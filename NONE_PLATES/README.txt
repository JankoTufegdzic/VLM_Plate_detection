NONE_PLATES — staging folder for candidate no-plate images.

25 of the 26 images supplied here were verified plate-free and imported into
dataset/images as NONE--10 .. NONE--35 (see dataset/none_plates_import.json).
Their label files are empty, which is the correct YOLO encoding for an image
with no objects.

rejected_contains_plates/--112.jpeg was NOT imported: it shows a silver car
whose front plate is legible behind a pole, plus a second plate on the car
behind. It is not a negative example. To use it, give it a filename encoding
its registrations per DATASET_NAMING.txt, add bounding boxes, and note that
it would then need to be included in an evaluation run.
