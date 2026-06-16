from pathlib import Path

def parse_nodes(inp_path: Path|str, area_tag: str | None = None):
    inp_path = Path(inp_path)
    nodes = []
    with open(inp_path) as f:
        read_flag = False
        for raw_line in f.readlines():
            line = raw_line.strip().split(";", maxsplit=1)[0].strip()
            if line == "[RESERVOIRS]":
                break
            if line == "[JUNCTIONS]":
                read_flag = True
                continue
            
            if line and read_flag:
                tokens = raw_line.strip().split(";")
                if len(tokens) > 1:
                    area = tokens[-1].strip()
                node = tokens[0].strip().split()[0].strip()
                if not area_tag:
                    nodes.append(node)
                else:
                    if area == area_tag:
                        nodes.append(node)
    return nodes

def parse_pipes(inp_path: Path|str, area_tag: str | None = None):
    inp_path = Path(inp_path)
    nodes = []
    with open(inp_path) as f:
        read_flag = False
        for raw_line in f.readlines():
            line = raw_line.strip().split(";", maxsplit=1)[0].strip()
            if line == "[PUMPS]":
                break
            if line == "[PIPES]":
                read_flag = True
                continue
            
            if line and read_flag:
                tokens = raw_line.strip().split(";")
                if len(tokens) > 1:
                    area = tokens[-1].strip()
                node = tokens[0].strip().split()[0].strip()
                if not area_tag:
                    nodes.append(node)
                else:
                    if area == area_tag:
                        nodes.append(node)
    return nodes


if __name__ == "__main__":
    LT_inp = "data/raw/L-TOWN/L-TOWN.inp"
    LTA_inp = "data/raw/L-TOWN-A/L-TOWN_AreaA.inp"
    print(len(parse_pipes(LT_inp, "Area C")))
