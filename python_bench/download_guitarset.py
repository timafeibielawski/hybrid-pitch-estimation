import mirdata
ds = mirdata.initialize("guitarset", data_home=r"..\data\guitarset")
ds.download(partial_download=["annotations", "audio_mic"])
solo_ids = [tid for tid in ds.track_ids if "solo" in tid]
print(f"[OK] Downloaded GuitarSet. Found {len(solo_ids)} solo tracks. First 3:", solo_ids[:3])
