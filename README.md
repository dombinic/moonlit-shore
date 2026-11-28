# Moonlit Shore

An animated ASCII ocean night: moonlight glittering on waves, surf running up a rippled sandy beach with scuttling crabs, shooting stars and a lighthouse. The wave sets repeat every 64 seconds.

![demo](demo.gif)

## Run
    pip install -r requirements.txt
    python shore.py                  # Space pause, R restart, S screenshot, Esc exit
    python shore.py --gif demo.gif    # 12 s clip (not a seamless loop)

## How it works
- **Light first, letters second:** each cell gets an ink colour, a background light and then a glyph.
- **Ocean:** 48 summed waves obeying the deep-water relation w^2 = gk, with frequencies rounded so the loop closes.
- **Moonlight:** per-cell ray casting, mirror reflection about the wave normal, Schlick's Fresnel approximation. Extra sparkle and haze are artistic effects.
- **Anti-aliasing:** waves too small for a distant cell are faded out and their slope variance widens the glint.
- **Sand:** a static heightfield with Lambert shading from its surface normals.
- **Beach life:** two-frame sprites with pause-and-scuttle motion.
- **Breakers:** swells with height are projected into the same camera. They rise, peel, throw spray and roll in as whitewater. Their shapes are hand-designed, not a fluid simulation.
- **Surf:** each wave drives the waterline, drawing it back before impact and pushing it up the beach afterward.
- **Drawing:** a cached glyph atlas composites every cell in one NumPy operation.

## Credit
Style inspired by the AURORA piece by [dwcminh](https://github.com/dwcminh/ascii-art). Code written with AI assistance (Claude), including the wave and reflection math.
