from libs.common import Common

class Container(Common):
    def __init__(self):
        super().__init__()
        self.elements = {}

    def getMultiAttValues(self, property_name: str):
        return [element.get(property_name) for element in self.elements.values()]

    def getKeys(self, container_flg = False, sorted_flg = False):
        if container_flg:
            keys = list(self.elements.keys())
        else:
            keys = self.getMultiAttValues('id')
            
        if sorted_flg:
            keys.sort()

        return keys
    
    def count(self):
        return len(self.elements)
    
    # 存在しないキーのエラーに出すキーの数
    MISSING_KEY_EXAMPLES = 10

    def _missingKeyError(self, key):
        """存在しないキーの KeyError。箱の名前とあるキーの例を入れ，型の違い（3 と '3'）にも気づけるようにする。"""
        keys = list(self.elements.keys())
        if not keys:
            detail = 'empty'
        elif len(keys) <= self.MISSING_KEY_EXAMPLES:
            detail = 'keys: ' + ', '.join(repr(k) for k in keys)
        else:
            examples = ', '.join(repr(k) for k in keys[:self.MISSING_KEY_EXAMPLES])
            detail = f'keys: {examples}, ...; {len(keys)} keys'
        return KeyError(f'{key!r} is not in {type(self).__name__} ({detail})')

    def __getitem__(self, key):
        try:
            return self.elements[key]
        except KeyError:
            raise self._missingKeyError(key) from None
    
    def getAll(self, sorted_flg = False):
        if sorted_flg == False:
            return list(self.elements.values())
    
        elements = []
        for key in self.getKeys(container_flg=True, sorted_flg=True):
            elements.append(self[key])
        
        return elements

    def items(self, sorted_flg = False):
        if sorted_flg == False:
            return self.elements.items()

        items = []
        for key in self.getKeys(container_flg=True, sorted_flg=True):
            items.append((key, self[key]))
        
        return items
    
    def add(self, element, element_id = None):
        if element_id is None:
            self.elements[element.get('id')] = element
        else:
            self.elements[element_id] = element
        
    def delete(self, element_id):
        try:
            self.elements.pop(element_id)
        except KeyError:
            raise self._missingKeyError(element_id) from None
    
    def findAll(self, conditions):
        found_elements = []
        for element in self.elements.values():
            if all(element.get(key) == value for key, value in conditions.items()):
                found_elements.append(element)
        return found_elements