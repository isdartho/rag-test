from config import _CHUNK_OVERLAP, _CHUNK_SIZE

def basic_char_split_with_overlap(data: str, chunk_size=_CHUNK_SIZE, chunk_overlap=_CHUNK_OVERLAP):
    try:
        if chunk_overlap >= chunk_size:
            raise Exception("chunk_overlap cannot be >= chunk size!")
        data_length = len(data)
        if data_length == 0:
            return []
        if data_length <= chunk_size:
            return [data]
        chunks = []
        frame_start = 0
        frame_end = chunk_size if chunk_size < data_length else data_length
        print(f"Total: {data_length}")
        while True:
            frame = data[frame_start:frame_end]
            chunks.append(frame)
            if frame_end == data_length:
                break
            frame_start = frame_end - chunk_overlap
            frame_end = min(frame_start + chunk_size, data_length)
        return chunks
    except Exception as e:
        print(f"Error: {e}")
        raise e