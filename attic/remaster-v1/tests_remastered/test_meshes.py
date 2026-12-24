"""Mesh builders: closed, outward-facing geometry that matches the sprites it was rebuilt from."""

from collections import Counter

from starbound_horizons.render.sprites import SHIP_COLORS, SHIP_ROWS, make_ship_sprite

from remastered.gfx import meshes


def _outward_faces(mesh):
    s, v = mesh.stride, mesh.vertices
    bad = 0
    for i in range(0, len(mesh.indices), 3):
        a, b, c = (v[mesh.indices[i + k] * s: mesh.indices[i + k] * s + 3] for k in range(3))
        e1 = [b[j] - a[j] for j in range(3)]
        e2 = [c[j] - a[j] for j in range(3)]
        n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        centre = [(a[j] + b[j] + c[j]) / 3 for j in range(3)]
        if sum(n[j] * centre[j] for j in range(3)) < -1e-9:
            bad += 1
    return bad


def test_spheres_and_rocks_face_outwards():
    assert _outward_faces(meshes.uv_sphere(24, 12)) == 0
    for variant in range(8):
        assert _outward_faces(meshes.rock_mesh(variant)) == 0


def test_ship_voxels_keep_the_sprite_silhouette():
    pixels = [[SHIP_COLORS.get(ch) for ch in row] for row in SHIP_ROWS]
    mesh = meshes.voxel_mesh(pixels)
    (x0, _, z0), (x1, _, z1) = mesh.bounds()
    assert (x1 - x0, z1 - z0) == (len(SHIP_ROWS[0]), len(SHIP_ROWS))  # one unit per original pixel
    # Reading the real sprite gives the same grid as the source rows.
    assert meshes.pixels_from_surface(make_ship_sprite()) == pixels


def test_voxel_mesh_caps_every_pixel_and_walls_every_outline_edge():
    pixels = [[SHIP_COLORS.get(ch) for ch in row] for row in SHIP_ROWS]
    mesh = meshes.voxel_mesh(pixels)
    s = mesh.stride
    normals = Counter()
    for q in range(0, len(mesh.indices), 6):  # every quad starts a run of 6 indices
        i = mesh.indices[q]
        normals[tuple(mesh.vertices[i * s + 3:i * s + 6])] += 1
    opaque = sum(1 for row in pixels for c in row if c is not None)
    assert normals[(0.0, 1.0, 0.0)] == opaque and normals[(0.0, -1.0, 0.0)] == opaque
    outline = 0
    for y, row in enumerate(pixels):
        for x, c in enumerate(row):
            if c is None:
                continue
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                inside = 0 <= ny < len(pixels) and 0 <= nx < len(pixels[ny]) and pixels[ny][nx] is not None
                outline += not inside
    walls = sum(n for k, n in normals.items() if k[1] == 0.0)
    assert walls >= 2 * outline  # upper and lower half of each outer wall, plus inner steps


def test_asteroid_tones_follow_the_original_sprite_rng():
    from starbound_horizons.render.palette import PALETTE
    from starbound_horizons.render.sprites import make_asteroid_sprite

    for seed in range(40):
        tones = meshes.asteroid_tones(seed, 9)
        sprite = make_asteroid_sprite(seed, 9)
        colours = {tuple(sprite.get_at((x, y)))[:3] for y in range(sprite.get_height())
                   for x in range(sprite.get_width()) if sprite.get_at((x, y)).a}
        assert colours <= set(tones) | {PALETTE["umber"], PALETTE["gunmetal"]}


def test_station_mesh_is_unit_sized():
    (x0, _, z0), (x1, _, z1) = meshes.station_mesh("trade_hub").bounds()
    assert 1.8 < x1 - x0 < 2.2 and 1.8 < z1 - z0 < 2.2
