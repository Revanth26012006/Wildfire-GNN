import numpy as np
from PIL import Image

def extract_burn_mask(image_file):
    """
    Converts uploaded image into a burn mask.
    Bright pixels = burned.
    """
    img = Image.open(image_file).convert("RGB")
    arr = np.array(img)

    gray = arr.mean(axis=2)
    mask = (gray > 180).astype(np.uint8)  # burned = 1

    return mask

def mask_to_node_ids(mask, nodes_df, sw_lat, sw_lon, ne_lat, ne_lon):
    """
    Converts burned pixels to node_ids using bounding box mapping.
    """
    h, w = mask.shape
    burned_pixels = np.argwhere(mask == 1)

    if len(burned_pixels) == 0:
        return set()

    burned_nodes = set()

    # sample pixels for speed
    for (r, c) in burned_pixels[::50]:
        lat = ne_lat - (r / h) * (ne_lat - sw_lat)
        lon = sw_lon + (c / w) * (ne_lon - sw_lon)

        dist = (nodes_df["lat"] - lat) ** 2 + (nodes_df["lon"] - lon) ** 2
        nid = int(nodes_df.loc[dist.idxmin(), "node_id"])
        burned_nodes.add(nid)

    return burned_nodes
