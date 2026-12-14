from dataclasses import replace

from evolution.routing import RoutingDataset, RoutingExample


def test_pin_covers_literal_requests_and_execution_order():
    a = RoutingExample('a', 'Book a trip', 'travel')
    b = RoutingExample('b', 'Share the plan', None, kind='hard_negative', decoy='travel')
    pin = RoutingDataset([a, b]).digest()
    assert pin != RoutingDataset([replace(a, query=a.query + '。取消请求'), b]).digest()
    assert pin != RoutingDataset([b, a]).digest()
    assert pin != RoutingDataset([a, replace(b, decoy='calendar')]).digest()
