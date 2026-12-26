# Notes on the data

## velocities.csv

| column | meaning |
| --- | --- |
| bjd | barycentric Julian date of mid-exposure, days |
| instrument | spectrograph, A or B |
| rv | radial velocity, m/s, positive when the star recedes; the Earth's motion has been removed |
| rv_err | one standard deviation of the random error in rv, m/s |
| activity | strength of the H-alpha line core relative to the nearby continuum, dimensionless |

The random errors are independent and Gaussian. `rv_err` includes photon noise, calibration noise and the
star's granulation. It does not include the effect of active regions.

The activity index is measured in the same way from the spectra of both instruments, to 0.0001. It rises
when active regions face us.

## standard.csv

The columns are the same, without the activity index. The standard is a quiet star without companions,
and its true velocity is constant. It was observed next to the target on every night, with the same set-up.

## The spectrographs

A covers 440 to 680 nm and B covers 650 to 1050 nm. They are at different observatories.

Each instrument measures a star's velocity by comparing its spectra with a template built from that star's
own spectra, taken with the same instrument. Velocities are therefore relative to a zero point that is
different for each pair of star and instrument.

## The star

Active regions slow the rising gas in the star's surface, which shifts its lines. The shift is proportional
to the area of the regions facing us. Its size depends on wavelength.
