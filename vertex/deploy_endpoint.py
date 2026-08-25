"""Deploy the MS-lesion custom serving container to a Vertex AI Endpoint
(live online prediction).

Prereqs (see vertex/DEPLOY.md for the full walkthrough):
  1. gcloud auth login && gcloud config set project PROJECT_ID
  2. Billing enabled on PROJECT_ID, and these APIs enabled:
     aiplatform.googleapis.com, storage.googleapis.com, cloudbuild.googleapis.com,
     artifactregistry.googleapis.com
  3. A GCS bucket, with the trained checkpoint (runs/best.pt) uploaded to it.
  4. Build + push the serving image:
     gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT_ID/REPO/ms-lesion-server \
         -f vertex/Dockerfile.serve .
  5. python vertex/deploy_endpoint.py --project PROJECT_ID --bucket YOUR_BUCKET \
         --image REGION-docker.pkg.dev/PROJECT_ID/REPO/ms-lesion-server \
         --checkpoint-gcs-uri gs://YOUR_BUCKET/ms-lesion/runs/best.pt

This creates (or reuses, with --endpoint-id) a Vertex AI Endpoint and deploys
a GPU-backed instance of the model to it. The endpoint bills continuously
while deployed - see the "tear down" step in DEPLOY.md when you're done
testing.
"""
import argparse
from google.cloud import aiplatform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--region", default="us-central1")
    p.add_argument("--image", required=True,
                    help="serving container image URI (built from vertex/Dockerfile.serve)")
    p.add_argument("--checkpoint-gcs-uri", required=True,
                    help="gs:// path to the trained checkpoint (e.g. runs/best.pt)")
    p.add_argument("--output-gcs-prefix", default=None,
                    help="default gs:// folder for prediction outputs when a request "
                         "doesn't specify output_uri_prefix itself "
                         "(default: gs://BUCKET/ms-lesion/predictions)")
    p.add_argument("--machine", default="n1-standard-8")
    p.add_argument("--gpu", default="NVIDIA_TESLA_T4",   # L4: NVIDIA_L4, A100: NVIDIA_TESLA_A100
                    help="accelerator type - check quota for this before picking one, see DEPLOY.md")
    p.add_argument("--endpoint-id", default=None,
                    help="reuse an existing endpoint instead of creating a new one")
    p.add_argument("--display-name", default="ms-lesion-attention-unet")
    args = p.parse_args()

    output_prefix = args.output_gcs_prefix or f"gs://{args.bucket}/ms-lesion/predictions"

    aiplatform.init(project=args.project, location=args.region,
                    staging_bucket=f"gs://{args.bucket}/staging")

    model = aiplatform.Model.upload(
        display_name=args.display_name,
        serving_container_image_uri=args.image,
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        serving_container_ports=[8080],
        serving_container_environment_variables={
            "MODEL_CHECKPOINT_GCS_URI": args.checkpoint_gcs_uri,
            "OUTPUT_GCS_PREFIX": output_prefix,
        },
    )
    print(f"[deploy] model uploaded: {model.resource_name}")

    if args.endpoint_id:
        endpoint = aiplatform.Endpoint(args.endpoint_id)
        print(f"[deploy] reusing endpoint: {endpoint.resource_name}")
    else:
        endpoint = aiplatform.Endpoint.create(display_name=f"{args.display_name}-endpoint")
        print(f"[deploy] created endpoint: {endpoint.resource_name}")

    model.deploy(
        endpoint=endpoint,
        machine_type=args.machine,
        accelerator_type=args.gpu,
        accelerator_count=1,
        min_replica_count=1,
        max_replica_count=1,
        sync=True,
    )
    print(f"[done] deployed. Endpoint resource name: {endpoint.resource_name}")
    print(f"[done] endpoint ID (for --endpoint-id / test_endpoint.py): {endpoint.name}")


if __name__ == "__main__":
    main()
