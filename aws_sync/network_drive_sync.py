import os
import time
import boto3
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

WATCH_FOLDER = r"E:\NatWest\Engineering Practice\langchain\nnp-ai\aws_sync\Network Drive"     # network drive
S3_BUCKET = "documents"

S3_ENDPOINT = "http://localhost:4566"

s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    aws_access_key_id="test",
    aws_secret_access_key="test",
    region_name="us-east-1"
)


def wait_for_file_complete(file_path, timeout=60):
    """
    Wait until file stops growing (copy finished)
    """
    previous_size = -1
    start = time.time()

    while True:
        current_size = os.path.getsize(file_path)

        if current_size == previous_size:
            return True

        previous_size = current_size
        time.sleep(2)

        if time.time() - start > timeout:
            return False


class FileHandler(FileSystemEventHandler):

    def on_created(self, event):

        if event.is_directory:
            return

        file_path = event.src_path
        filename = os.path.basename(file_path)

        print(f"New file detected: {filename}")

        if not wait_for_file_complete(file_path):
            print("File copy incomplete. Skipping.")
            return

        try:

            print("Uploading to S3...")

            s3.upload_file(
                file_path,
                S3_BUCKET,
                filename
            )

            print(f"Uploaded → s3://{S3_BUCKET}/{filename}")

        except Exception as e:
            print("Upload failed:", str(e))


def main():

    event_handler = FileHandler()
    observer = Observer()

    observer.schedule(event_handler, WATCH_FOLDER, recursive=False)
    observer.start()

    print(f"Watching folder: {WATCH_FOLDER}")

    try:
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        observer.stop()

    observer.join()


if __name__ == "__main__":
    main()