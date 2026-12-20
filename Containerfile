FROM rust:1.100-slim@sha256:bdf548b9314415469f081d13981d641e7720fb716ca288af2006993cdf8fd819 AS builder
WORKDIR /build
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY src ./src
RUN cargo build --release --locked --bin evolve \
    && install -D -m 0755 target/release/evolve /out/usr/local/bin/evolve \
    && test -x /out/usr/local/bin/evolve \
    && test "$(od -An -tx1 -N4 /out/usr/local/bin/evolve | tr -d ' \n')" = "7f454c46" \
    && test -z "$(find /out -type f -name '*.py' -print -quit)" \
    && test -z "$(find /out \( -name python3 -o -name pip -o -name pip3 \) -print -quit)"

FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f
COPY --from=builder --chown=65532:65532 /out/usr/local/bin/evolve /usr/local/bin/evolve
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/evolve"]
CMD ["--help"]
