# Security policy

## Supported versions

FluidForm is alpha software. Fixes go into the latest release only.

## Reporting a vulnerability

Please don't open a public issue. Use GitHub's private vulnerability
reporting instead: on the repository's **Security** tab, choose
**Report a vulnerability**. You'll get a reply within a week.

Things that are in scope:

- loading a scene file (`load_scene`) or a mesh (`MeshObject`) that makes
  FluidForm run code, or read or write files it shouldn't;
- anything in the package that reaches the network or writes outside the
  paths it was given.

A `CustomSDF` runs the WGSL and Python you give it, by design. Treat a
script that builds a FluidForm scene like any other Python script: only run
ones you trust.
