"""Submit the MS-lesion training job to Vertex AI (custom container).

Prereqs:
  1. gcloud auth login && gcloud config set project PROJECT_ID
  2. Build the container:  gcloud builds submit --tag gcr.io/PROJECT_ID/ms-lesion-trainer -f vertex/Dockerfile .
  3. Upload data:          gsutil -m cp -r ./data gs://YOUR_BUCKET/ms-lesion/data
  4. python vertex/submit_vertex_job.py --project PROJECT_ID --bucket YOUR_BUCKET
"""
import argparse
from google.cloud import aiplatform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--region", default="us-central1")
    p.add_argument("--machine", default="n1-standard-8")
    p.add_argument("--gpu", default="NVIDIA_TESLA_T4",   # L4: NVIDIA_L4, A100: NVIDIA_TESLA_A100
                   help="accelerator type")
    p.add_argument("--epochs", type=int, default=200)
    args = p.parse_args()

    aiplatform.init(project=args.project, region=args.region,
                    staging_bucket=f"gs://{args.bucket}/staging")

    job = aiplatform.CustomContainerTrainingJob(
        display_name="ms-lesion-attention-unet",
        container_uri=f"gcr.io/{args.project}/ms-lesion-trainer",
    )

    # Data + outputs live in GCS; gcsfuse mounts make them look like local dirs.
    model_out = job.run(
        args=[
            "--config", "configs/config.yaml",
            "--data_root", f"/gcs/{args.bucket}/ms-lesion/data",
            "--out_dir", f"/gcs/{args.bucket}/ms-lesion/runs",
            "--epochs", str(args.epochs),
        ],
        replica_count=1,
        machine_type=args.machine,
        accelerator_type=args.gpu,
        accelerator_count=1,
        boot_disk_size_gb=200,
        sync=True,
    )
    print("Model artifact:", model_out)


if __name__ == "__main__":
    main()
