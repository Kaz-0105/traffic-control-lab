"""SUMO の車線上の位置を，Vissim のリンク上の位置に直す（docs/design/sumo-backend.md 5 章）。

- 分割された edge（'1[0]', '1[1]'）と，その間の内部車線は元のリンクにまとめ，下流の端（停止線側）を合わせる。
  netconvert は交差点の手前で edge を短くするので，上流の端ではなく下流の端からの距離で合わせる。
- コネクタ（交差点の内部車線）は，内部車線の長さの合計をコネクタの長さに伸び縮みさせる。
- 車線の番号は SUMO の 0 始まり（右端が 0）を Vissim の 1 始まりに直す。
"""


class LanePositionMap:
    def __init__(self, mapping):
        lane_lengths = mapping['lane_lengths']
        # SUMO の車線 ID -> (Vissim のリンク, 車線, 定数, 係数, リンクの長さ)。Vissim の位置 = 定数 + 係数 * SUMO の位置
        self.lane_map = {}

        for link_no, link in mapping['links'].items():
            edges = link['edges']
            for lane_offset in range(link['num_lanes']):
                # 下流から順に，各区間（edge の車線と継ぎ目の内部車線）より下流の長さを積む
                pieces = []
                for index, edge_id in enumerate(edges):
                    pieces.append(f'{edge_id}_{lane_offset}')
                    if index < len(link['joints']):
                        pieces.extend(link['joints'][index].get(lane_offset, []))
                downstream = 0.0
                for lane_id in reversed(pieces):
                    length = lane_lengths[lane_id]
                    self.lane_map[lane_id] = (
                        link_no, lane_offset + 1, link['length'] - downstream - length, 1.0, link['length'],
                    )
                    downstream += length

        for connector_no, connector in mapping['connectors'].items():
            for lane_offset, lane in enumerate(connector['lanes']):
                chain_length = sum(lane_lengths[lane_id] for lane_id in lane['via'])
                if chain_length <= 0:
                    continue
                scale = connector['length'] / chain_length
                before = 0.0
                for lane_id in lane['via']:
                    self.lane_map[lane_id] = (connector_no, lane_offset + 1, scale * before, scale, connector['length'])
                    before += lane_lengths[lane_id]

    def toVissim(self, lane_id, position):
        """(SUMO の車線 ID, 車線上の位置 m) -> (Vissim のリンク, 車線, リンク上の位置 m)。対応しなければ None"""
        entry = self.lane_map.get(lane_id)
        if entry is None:
            return None
        link_no, lane_index, offset, scale, length = entry
        return link_no, lane_index, min(max(offset + scale * position, 0.0), length)

    def lanesOfLink(self, link_no):
        return sorted(lane_id for lane_id, entry in self.lane_map.items() if entry[0] == link_no)
