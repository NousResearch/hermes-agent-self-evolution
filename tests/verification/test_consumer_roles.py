from evolution.verification.consumer_roles import sites


def test_identify_matching_reader_and_writer_even_in_generator():
    source = """from package.refs import encode as fmt
def save(p):
    return f'@image:{fmt(p)}'
def read(paths):
    return any(fmt(p) != token for p, token in paths)
"""
    assert sites(source, "package.refs", "encode") == [
        (3, "save", "interpolation"), (5, "read", "comparison")]
    assert sites(source, "another.module", "encode") == []
