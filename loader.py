from langchain_community.document_loaders import YoutubeLoader

def load_youtube_transcript(url:str):
    loader = YoutubeLoader.from_youtube_url(
        url,
        add_video_info = True,
        language = ["en"]
    )

    docs = loader.load()
    return docs