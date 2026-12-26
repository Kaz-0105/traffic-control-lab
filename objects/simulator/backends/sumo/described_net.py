"""道路網の記述（inpx_topology.describeNetwork の dict）を，Vissim の Net と同じ形で読めるようにする。

NetworkBuilder は COM の Net を get_child / get_all / read_attributes で辿る。SUMO のときはこれを渡す（D3）。
要素（DescribedElement）とコレクション（DescribedCollection）は，そのまま SUMO のポートの「ハンドル」になる。
要素は Vissim の番号（attributes['No']）と所属（kind）を持つので，アダプタはこれで対応表を引く（D1）。
"""


class DescribedElement:
    def __init__(self, kind, attributes, parent=None, **children):
        self.kind = kind
        self.attributes = dict(attributes)
        self.parent = parent
        for name, child in children.items():
            setattr(self, name, child)

    @property
    def no(self):
        return self.attributes['No']

    def AttValue(self, attribute):
        return self.attributes[attribute]

    def SetAttValue(self, attribute, value):
        raise TypeError(f'{self.kind} {self.no}: SUMO のハンドルには属性を書き込めない（{attribute}）')

    def __repr__(self):
        return f'DescribedElement({self.kind}, {self.no})'


class DescribedCollection:
    def __init__(self, kind, elements):
        self.kind = kind
        self.elements = list(elements)

    def GetAll(self):
        return tuple(self.elements)

    def GetMultipleAttributes(self, attributes):
        return tuple(tuple(element.attributes[attribute] for attribute in attributes) for element in self.elements)

    @property
    def Count(self):
        return len(self.elements)

    @property
    def numbers(self):
        return [element.no for element in self.elements]


def _collection(kind, rows, parent=None):
    elements = []
    for row in rows:
        attributes = {name: value for name, value in row.items() if not isinstance(value, list)}
        element = DescribedElement(kind, attributes, parent)
        for name, value in row.items():
            if isinstance(value, list):
                setattr(element, name, _collection(name, value, element))
        elements.append(element)
    return DescribedCollection(kind, elements)


class DescribedNet:
    def __init__(self, description):
        for name, rows in description.items():
            setattr(self, name, _collection(name, rows))
