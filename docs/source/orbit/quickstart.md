(_orbit_quickstart)=
# Quickstart

## Simulating an observation on the orbit
`time_at_tangent_latitude` finds when the tangent point reaches a latitude, and
`config={"observation_method": "orbit"}` takes the viewing geometry from the orbit at that time:

```{code-block} python
import numpy as np

from hawcsimulator.ali import ALISimulator
from hawcsimulator.geometry.observation import observation_geometry
from hawcsimulator.geometry.orbit import NOMINAL_ORBIT, time_at_tangent_latitude

# The first time on or after midday UTC on 21 June 2026 that the tangent point
# crosses 45 N northbound, which is on the daylit side of the orbit
time = time_at_tangent_latitude(NOMINAL_ORBIT, 45.0, np.datetime64("2026-06-21T12:00"))

data = ALISimulator().run(
    ["observation", "l2", "l2_truth"],
    {"time": time, "l2_cfg": {"minimizer": {"verbose": 0}}},
    config={"observation_method": "orbit", "atmosphere_method": "omps_calipso_era5"},
)

geometry = observation_geometry(data["observation"].observation)
```

`observation_geometry` gives each line of sight's tangent point, observer position, solar zenith
angle and relative solar azimuth (0° is forward scatter).  At 45° N in June the 25 km tangent point
has a solar zenith angle of about 25° and a relative solar azimuth of about 44°: forward scatter.
`SHOWSimulator` takes the orbit the same way.

The instrument looks behind the spacecraft, so the tangent points are about 2,400 km south of it,
where the spacecraft was a few minutes earlier.  `tangent_point_geometry` gives the spacecraft's
position and the 25 km tangent point at any times:

```{code-block} python
import matplotlib.pyplot as plt
import pandas as pd

from hawcsimulator.geometry.orbit import tangent_point_geometry

# The 15 minutes up to the observation, every 10 s
track = tangent_point_geometry(
    NOMINAL_ORBIT, time + pd.to_timedelta(np.arange(-900, 1, 10), unit="s")
)

plt.figure()
plt.plot(track["spacecraft_longitude"], track["spacecraft_latitude"], label="Spacecraft")
plt.plot(track["tangent_longitude"], track["tangent_latitude"], label="25 km tangent point")
plt.plot(
    geometry["observer_longitude"][0],
    geometry["observer_latitude"][0],
    "ko",
    label="The spacecraft at the observation",
)
plt.plot(
    geometry["tangent_longitude"],
    geometry["tangent_latitude"],
    "k.",
    label="The observation's tangent points",
)
plt.xlabel("Longitude [°E]")
plt.ylabel("Latitude [°N]")
plt.legend(loc="lower left")
```

![The spacecraft and the 25 km tangent point over the 15 minutes up to the observation](../img/orbit_quickstart_1.png)

## Choosing the time
`time_at_tangent_latitude(orbit, latitude, after)` returns the first time from `after` that the
25 km tangent point crosses `latitude`, moving north, as a UTC `pandas.Timestamp`; `ascending=False`
gives the southbound crossing instead, and `tangent_altitude` follows a different line of sight.  On
the nominal orbit the northbound crossing is in daylight, and the southbound one is dark except near
the summer pole: in June, for example, the tangent point at 75°N is in daylight both ways.  The
simulator rejects an observation whose solar zenith angle at 25 km is over `maximum_allowed_sza`
(88° by default).

Each crossing starts from the previous one, so these times are along one pass:

```{code-block} python
latitudes = (20.0, 40.0, 60.0, 75.0)
times = []
after = np.datetime64("2026-06-21T12:00")
for latitude in latitudes:
    after = time_at_tangent_latitude(NOMINAL_ORBIT, latitude, after)
    times.append(after)

simulator = ALISimulator()
results = [
    simulator.run(
        ["l2", "l2_truth"],
        {"time": time, "l2_cfg": {"minimizer": {"verbose": 0}}},
        config={"observation_method": "orbit", "atmosphere_method": "omps_calipso_era5"},
    )
    for time in times
]
```

The `omps_calipso_era5` atmosphere takes the aerosol at the observation's latitude from one OMPS-LP
curtain, which covers about 5°N to 80°N; south of that it has no aerosol.  Along the pass:

```{code-block} python
fig, axes = plt.subplots(1, len(results), sharey=True, figsize=(10, 4))
for ax, latitude, time, data in zip(axes, latitudes, times, results):
    l2 = data["l2"].isel(observation_set=0, across_track=0)
    truth = data["l2_truth"].isel(observation_set=0, across_track=0)
    lower = float(l2["lower_altitude_limit"])
    l2 = l2.sel(altitude=slice(lower, 40000))
    truth = truth.sel(altitude=slice(lower, 40000))

    ax.errorbar(
        l2["aerosol_extinction"] * 1e6,
        l2["altitude"] / 1000,
        xerr=l2["aerosol_extinction_noise_error"] * 1e6,
        label="Retrieved",
    )
    ax.plot(truth["aerosol_extinction"] * 1e6, truth["altitude"] / 1000, label="True")
    ax.set_title(f"{latitude:g}°N at {time:%H:%M} UTC")
    ax.set_xlabel("Extinction at 745 nm\n[10$^{-6}$ m$^{-1}$]")
axes[0].set_ylabel("Altitude [km]")
axes[0].set_ylim(5, 40)
axes[0].legend()
fig.tight_layout()
```

![Retrieved and true aerosol extinction at four latitudes along one pass](../img/orbit_quickstart_2.png)

## Looking ahead
`"look_azimuth": 0.0` in the input looks ahead along the orbit, which puts forward scatter in the
southern hemisphere instead.  The tangent point is then ahead of the spacecraft, so give
`time_at_tangent_latitude` the same `look_azimuth`:

```{code-block} python
time = time_at_tangent_latitude(
    NOMINAL_ORBIT, -45.0, np.datetime64("2026-12-21"), look_azimuth=0.0
)
data = ALISimulator().run(
    ["l2"],
    {"time": time, "look_azimuth": 0.0},
    config={"observation_method": "orbit", "atmosphere_method": "omps_calipso_era5"},
)
```

Over one orbit in December, looking behind sees forward scatter (a scattering angle under 90°) north
of about 20°S and looking ahead south of it.  The hooks near 80°S are the end of the southbound
half of the orbit, which in December is in daylight from about 69°S:

```{code-block} python
# One orbit from the start of 21 December, every 20 s
orbit_times = np.datetime64("2026-12-21") + np.arange(0, 5640, 20).astype("timedelta64[s]")

plt.figure()
for look_azimuth, label in ((180.0, "Looking behind (180)"), (0.0, "Looking ahead (0)")):
    track = tangent_point_geometry(NOMINAL_ORBIT, orbit_times, look_azimuth=look_azimuth)
    daylit = track.isel(time=track["solar_zenith_angle"] <= 88)
    plt.plot(daylit["tangent_latitude"], daylit["scattering_angle"], ".", label=label)
plt.axhline(90.0, color="gray", linewidth=0.5)
plt.xlabel("25 km tangent latitude [°N]")
plt.ylabel("Scattering angle [°]")
plt.legend()
```

![The scattering angle at the 25 km tangent point over one orbit, looking behind and ahead](../img/orbit_quickstart_3.png)

## Other orbits
`orbit` in the input replaces the nominal orbit:

```{code-block} python
from hawcsimulator.geometry.orbit import CircularOrbit

# Sun-synchronous at 450 km, crossing the equator northbound at 10:30 local time
orbit = CircularOrbit.sun_synchronous(450e3, 10.5, np.datetime64("2026-01-01T00:00:00"))

time = time_at_tangent_latitude(orbit, 45.0, np.datetime64("2026-06-21"))
data = ALISimulator().run(
    ["l2"],
    {"time": time, "orbit": orbit},
    config={"observation_method": "orbit", "atmosphere_method": "omps_calipso_era5"},
)
```

`orbit.state(times)` gives the spacecraft's ECEF positions and directions of motion at any times,
and `orbit.local_time_of_ascending_node(times)` the local time it crosses the equator northbound.
See [the HAWC orbit](introduction.md) for the orbit model and its limitations.
