"""The figures of tutorial 9.2, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "chain": "From the Sun to the sensor, one stage at a time",
    "gases": "Who takes which colour",
    "noise": "A plume against the noise of EMIT",
    "narrow": "The Sun has dark lines of its own",
    "lamp": "A year of clear days over one piece of desert",
}


if __name__ == "__main__":
    f = fit("sun_to_sensor")
    lamp = f["lamp"]
    draw(
        "sun_to_sensor",
        "methane-sun-to-sensor",
        FIGURES,
        dict(
            thin(
                {
                    k: f[k]
                    for k in (
                        "angles",
                        "ground",
                        "sun",
                        "black",
                        "suns",
                        "channels_sun",
                        "noise",
                    )
                }
            ),
            plumes=thin(f["plumes"], 7),
            axis=f["axis"],
            centres=thin(f["centres"], 5),
            air=thin(f["air"], 3),
            channels=thin(f["channels"]),
            sets=thin(f["sets"], 3),
            narrow=dict(
                nm=thin(f["narrow"]["nm"], 6),
                **thin({k: f["narrow"][k] for k in ("sun", "air")}, 3),
            ),
            lamp=dict(
                days=lamp["days"],
                craft=lamp["craft"],
                water=thin(lamp["water"], 3),
                seen=thin(lamp["seen"]),
                models={
                    n: thin({k: lamp["models"][n][k] for k in ("x", "slope", "ground")})
                    for n in ("with", "without")
                },
            ),
        ),
    )
