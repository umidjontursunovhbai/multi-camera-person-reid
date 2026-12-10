# Multi-Camera Person Re-ID

Track people across several cameras and give each person one global ID.

Pipeline:

1. Detect people in each camera (YOLO11).
2. Track them inside each camera (ByteTrack / BoT-SORT).
3. Extract appearance embeddings (OSNet).
4. Match tracks across cameras to assign global IDs.

Evaluated on the WILDTRACK dataset with IDF1.

Status: work in progress.
