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
    
def recursive_char_splitter(data: str):
    seps = ["\n\n", "\n", ". ", " "]
    data = data.strip()

    def recurse(data: str, sep_index: int):
        if sep_index >= 4:
            return [data]
        sub_chunks = []
        final_chunks = []
        chunks = data.split(seps[sep_index])
        import pdb
        merge_chunk = ""
        for chunk in chunks:
            chunk = chunk.strip()
            if len(chunk + seps[sep_index] + merge_chunk) < 100:
                merge_chunk = merge_chunk + chunk + seps[sep_index]
            else:
                if merge_chunk != "":
                    sub_chunks.append(merge_chunk.strip())
                    merge_chunk = ""
                if len(chunk) > 100:
                    sub_chunks.append(chunk)
                else:
                    merge_chunk = chunk
        #flush merge_chunk
        if merge_chunk != "":
            sub_chunks.append(merge_chunk.strip())

        for chunk in sub_chunks:
            if len(chunk) > 100:
                final_chunks.extend(recurse(chunk, sep_index+1))
            else:
                final_chunks.append(chunk)
        return final_chunks
    
    chunks = recurse(data, 0)
    return chunks