"""Розбиття кадру на тайли з перекриттям."""


def tile_starts(length, tile, overlap):
    """Початки тайлів уздовж однієї осі; останній тайл притиснутий до краю."""
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


def tile_grid(width, height, tile, overlap):
    """Список (x0, y0) для всіх тайлів кадру, рядок за рядком."""
    return [(x0, y0)
            for y0 in tile_starts(height, tile, overlap)
            for x0 in tile_starts(width, tile, overlap)]
