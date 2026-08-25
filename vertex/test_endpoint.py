"""Send one real prediction request to a deployed Vertex AI endpoint and
report the result - the smoke test to run right after deploy_endpoint.py.

    python vertex/test_endpoint.py --project PROJECT_ID --bucket YOUR_BUCKET \
        --endpoint-id ENDPOINT_ID --case-id 013 \
        --tp1 /path/to/013_tp1.nii.gz --tp2 /path/to/013_tp2.nii.gz

Uploads the two local NIfTI files to GCS, calls the endpoint's /predict via
the Vertex AI SDK (which handles auth for you), and prints the lesion
statistics plus the GCS URIs of the resulting mask and uncertainty map.
Download them with:
    gsutil cp gs://.../013_pred.nii.gz .
and open in any NIfTI viewer (e.g. ITK-SNAP, 3D Slicer, or nibabel/matplotlib).
"""
import argparse
from google.cloud import aiplatform, storage


def upload(bucket_name, local_path, blob_path):
    client = storage.Client()
    client.bucket(bucket_name).blob(blob_path).upload_from_filename(local_path)
    return f"gs://{bucket_name}/{blob_path}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--region", default="us-central1")
    p.add_argument("--endpoint-id", required=True)
    p.add_argument("--case-id", default="test_case")
    p.add_argument("--tp1", required=True, help="local path to timepoint-1 FLAIR NIfTI")
    p.add_argument("--tp2", required=True, help="local path to timepoint-2 FLAIR NIfTI")
    # store_true combined with default=True can never be switched off, so the
    # negative flag is the one that has to carry the signal here.
    p.add_argument("--no-mc-dropout", action="store_true",
                    help="skip the MC-dropout uncertainty map (one forward pass, faster)")
    p.add_argument("--explain", action="store_true",
                    help="also request Grad-CAM++/attention maps. Research use only - "
                         "neither held up as an explanation of this model, and they roughly "
                         "double the request's GPU time. See README.md.")
    args = p.parse_args()

    aiplatform.init(project=args.project, location=args.region)

    print(f"[test] uploading inputs to gs://{args.bucket}/ms-lesion/test-inputs/{args.case_id}/")
    tp1_uri = upload(args.bucket, args.tp1, f"ms-lesion/test-inputs/{args.case_id}/tp1.nii.gz")
    tp2_uri = upload(args.bucket, args.tp2, f"ms-lesion/test-inputs/{args.case_id}/tp2.nii.gz")

    endpoint = aiplatform.Endpoint(args.endpoint_id)
    instance = {
        "case_id": args.case_id,
        "tp1_uri": tp1_uri,
        "tp2_uri": tp2_uri,
        "mc_dropout": not args.no_mc_dropout,
        "explain": args.explain,
        "output_uri_prefix": f"gs://{args.bucket}/ms-lesion/predictions/{args.case_id}",
    }
    print(f"[test] calling endpoint {args.endpoint_id} ...")
    response = endpoint.raw_predict(
        body=__import__("json").dumps({"instances": [instance]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    print("[test] response:")
    print(response.text if hasattr(response, "text") else response)


if __name__ == "__main__":
    main()
