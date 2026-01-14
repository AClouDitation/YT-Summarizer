import os
import json
import logging
import dataclasses
from datetime import datetime, timezone
from pprint import pprint
import google_auth_oauthlib.flow as gauth_flow
import googleapiclient.discovery
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import WebVTTFormatter
from langchain.tools import tool

logging.basicConfig(level=logging.INFO)

@dataclasses.dataclass
class YouTubeChannel:
    id: str
    title: str
    description: str

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/channel/{self.id}"


@dataclasses.dataclass
class YouTubeVideo:
    id: str
    channelId: str
    title: str
    publishedAt: datetime
    description: str
    transcript: str

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.id}"


class YouTubeTranscriptFetcher:
    SCOPES = ["https://www.googleapis.com/auth/youtube.readonly"]
    API_SERVICE_NAME = "youtube"
    API_VERSION = "v3"

    def __init__(self, secrets_dir="secrets", data_dir="data"):
        self.secrets_dir = secrets_dir
        self.data_dir = data_dir
        self.credentials = self._get_credentials()
        self.youtube = self._build_service()

    def _get_credentials(self):
        creds = None
        token_path = os.path.join(self.secrets_dir, "token.json")
        client_secrets_path = os.path.join(self.secrets_dir, "client_secret.json")

        if os.path.exists(token_path):
            creds = Credentials.from_authorized_user_file(token_path, self.SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = gauth_flow.InstalledAppFlow.from_client_secrets_file(
                    client_secrets_path,
                    scopes=self.SCOPES,
                    redirect_uri="urn:ietf:wg:oauth:2.0:oob",
                )

                auth_url, _ = flow.authorization_url(prompt="consent")
                print(
                    f"Please go to this URL and authorize the application: {auth_url}"
                )

                code = input("Enter the authorization code: ")
                flow.fetch_token(code=code)
                creds = flow.credentials

            with open(token_path, "w") as token:
                token.write(creds.to_json())

        return creds

    def _build_service(self):
        return googleapiclient.discovery.build(
            self.API_SERVICE_NAME, self.API_VERSION, credentials=self.credentials
        )

    def get_subscribed_channels(self):
        request = self.youtube.subscriptions().list(
            part="snippet",
            mine=True,
            maxResults=100,
        )
        response = request.execute()

        return [
            YouTubeChannel(
                id=item["snippet"]["resourceId"]["channelId"],
                title=item["snippet"]["title"],
                description=item["snippet"]["description"],
            )
            for item in response["items"]
        ]

    def get_video_transcript(self, video_id: str) -> str:
        try:
            transcripts = YouTubeTranscriptApi().fetch(
                video_id, languages=["zh-Hans", "en"]
            )
            return WebVTTFormatter().format_transcript(transcripts)
        except Exception as e:
            logging.error(f"Error fetching transcript for video ID {video_id}: {e}")
            return f"Video Transcript not available for video ID: {video_id}."

    def get_videos_from_channel(
        self, channel_id: str, published_after: datetime
    ) -> list[YouTubeVideo]:
        if published_after.tzinfo:
            published_after = published_after.astimezone(timezone.utc).replace(
                tzinfo=None
            )

        request = self.youtube.search().list(
            part="snippet",
            channelId=channel_id,
            publishedAfter=published_after.isoformat() + "Z",
            type="video",
            order="date",
            maxResults=5,
        )
        response = request.execute()
        return [
            YouTubeVideo(
                id=item["id"]["videoId"],
                channelId=item["snippet"]["channelId"],
                title=item["snippet"]["title"],
                publishedAt=datetime.fromisoformat(
                    item["snippet"]["publishedAt"].replace("Z", "+00:00")
                ),
                description=item["snippet"]["description"],
                transcript=self.get_video_transcript(item["id"]["videoId"]),
            )
            for item in response["items"]
        ]

    def run(self, fetch_from: datetime):
        date_str = fetch_from.strftime("%Y-%m-%d")

        channels_dir = os.path.join(self.data_dir, "channels")
        videos_dir = os.path.join(self.data_dir, "videos")

        channels_file = os.path.join(channels_dir, f"{date_str}_channels.json")
        videos_file = os.path.join(videos_dir, f"{date_str}_videos.json")

        if os.path.exists(channels_file):
            with open(channels_file, "r", encoding="utf-8") as f:
                channels = [YouTubeChannel(**c) for c in json.load(f)]
        else:
            os.makedirs(channels_dir, exist_ok=True)
            channels = self.get_subscribed_channels()
            with open(channels_file, "w", encoding="utf-8") as f:
                json.dump(
                    [dataclasses.asdict(channel) for channel in channels],
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

        logging.info(f"Total {len(channels)} channels fetched.")

        all_videos = []
        processed_channel_ids = set()

        if os.path.exists(videos_file):
            with open(videos_file, "r", encoding="utf-8") as f:
                try:
                    for v_data in json.load(f):
                        v_data["publishedAt"] = datetime.fromisoformat(
                            v_data["publishedAt"]
                        )
                        video = YouTubeVideo(**v_data)
                        all_videos.append(video)
                        processed_channel_ids.add(video.channelId)
                except json.JSONDecodeError:
                    logging.error(
                        f"Error decoding JSON from {videos_file}. Starting with an empty list."
                    )
                    pass

        logging.info(f"Total {len(all_videos)} videos loaded from existing file.")
        logging.info(
            f"{len(processed_channel_ids)} channels out of {len(channels)} already processed."
        )

        os.makedirs(videos_dir, exist_ok=True)

        for channel in channels:
            if channel.id in processed_channel_ids:
                continue

            logging.info(
                f"Fetching videos info for channel: {channel.title}; Id:{channel.id}"
            )
            try:
                channel_videos = self.get_videos_from_channel(channel.id, fetch_from)
            except Exception as e:
                logging.error(f"Error fetching videos for channel {channel.id}: {e}")
                continue

            if channel_videos:
                all_videos.extend(channel_videos)
                processed_channel_ids.add(channel.id)

                with open(videos_file, "w", encoding="utf-8") as f:
                    json.dump(
                        [dataclasses.asdict(vid) for vid in all_videos],
                        f,
                        indent=2,
                        ensure_ascii=False,
                        default=lambda x: (
                            x.isoformat() if isinstance(x, datetime) else str(x)
                        ),
                    )

        logging.info(
            "Finished fetching videos starting from %s. fetched a total of %d videos",
            date_str,
            len(all_videos),
        )
        return all_videos


@tool
def fetch_subscribed_videos(fetch_from: datetime) -> list[dict]:
    """Fetches videos from user's subscribed YouTube channels starting from a specific date.

    Args:
        fetch_from (datetime): The date from which to start fetching videos.

    Returns:
        str: A JSON string containing the fetched videos.
    """
    logging.info(f"Fetching subscribed videos starting from {fetch_from.isoformat()}")
    fetcher = YouTubeTranscriptFetcher()
    all_videos = fetcher.run(fetch_from)
    return [dataclasses.asdict(vid) for vid in all_videos],


if __name__ == "__main__":
    fetch_from = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    fetcher = YouTubeTranscriptFetcher()
    all_videos = fetcher.run(fetch_from)
    pprint({"videos": [vid.url for vid in all_videos]})
