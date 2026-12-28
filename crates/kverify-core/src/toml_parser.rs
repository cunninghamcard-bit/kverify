use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TomlVal {
    Str(String),
    Int(i64),
    Bool(bool),
    Arr(Vec<TomlVal>),
    Table(BTreeMap<String, TomlVal>),
}

impl TomlVal {
    pub fn as_table(&self) -> Result<&BTreeMap<String, TomlVal>, String> {
        match self {
            TomlVal::Table(m) => Ok(m),
            _ => Err("Expected TOML table".to_string()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            TomlVal::Str(s) => Ok(s.as_str()),
            _ => Err("Expected TOML string".to_string()),
        }
    }

    pub fn as_int(&self) -> Result<i64, String> {
        match self {
            TomlVal::Int(v) => Ok(*v),
            _ => Err("Expected TOML integer".to_string()),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            TomlVal::Bool(b) => Ok(*b),
            _ => Err("Expected TOML boolean".to_string()),
        }
    }

    pub fn as_arr(&self) -> Result<&[TomlVal], String> {
        match self {
            TomlVal::Arr(a) => Ok(a.as_slice()),
            _ => Err("Expected TOML array".to_string()),
        }
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '#' {
            return &line[..idx];
        }
    }
    line
}

fn parse_scalar_or_array(raw: &str) -> Result<TomlVal, String> {
    let s = raw.trim();
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(TomlVal::Str(s[1..s.len() - 1].to_string()));
    }
    if s == "true" {
        return Ok(TomlVal::Bool(true));
    }
    if s == "false" {
        return Ok(TomlVal::Bool(false));
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(TomlVal::Arr(Vec::new()));
        }
        let mut items = Vec::new();
        let mut cur = String::new();
        let mut in_str = false;
        let mut depth = 0i32;
        for ch in inner.chars() {
            if ch == '"' {
                in_str = !in_str;
                cur.push(ch);
            } else if !in_str && ch == '[' {
                depth += 1;
                cur.push(ch);
            } else if !in_str && ch == ']' {
                depth -= 1;
                cur.push(ch);
            } else if !in_str && depth == 0 && ch == ',' {
                let piece = cur.trim();
                if !piece.is_empty() {
                    items.push(parse_scalar_or_array(piece)?);
                }
                cur.clear();
            } else {
                cur.push(ch);
            }
        }
        let tail = cur.trim();
        if !tail.is_empty() {
            items.push(parse_scalar_or_array(tail)?);
        }
        return Ok(TomlVal::Arr(items));
    }
    match s.parse::<i64>() {
        Ok(v) => Ok(TomlVal::Int(v)),
        Err(_) => Err(format!("Invalid TOML literal: {}", s)),
    }
}

fn ensure_table_path<'a>(
    root: &'a mut BTreeMap<String, TomlVal>,
    path: &[String],
) -> Result<&'a mut BTreeMap<String, TomlVal>, String> {
    let mut cur = root;
    for seg in path {
        if !cur.contains_key(seg) {
            cur.insert(seg.clone(), TomlVal::Table(BTreeMap::new()));
        }
        let entry = cur.get_mut(seg).ok_or_else(|| "Missing table segment".to_string())?;
        cur = match entry {
            TomlVal::Table(t) => t,
            TomlVal::Arr(arr) => match arr.last_mut() {
                Some(TomlVal::Table(t)) => t,
                _ => return Err(format!("Invalid array-of-tables target: {}", seg)),
            },
            _ => return Err(format!("Key conflict on table path: {}", seg)),
        };
    }
    Ok(cur)
}

pub fn parse_toml(input: &str) -> Result<BTreeMap<String, TomlVal>, String> {
    let mut root: BTreeMap<String, TomlVal> = BTreeMap::new();
    let mut current_path: Vec<String> = Vec::new();

    for (line_no, raw_line) in input.lines().enumerate() {
        let cleaned = strip_toml_comment(raw_line).trim();
        if cleaned.is_empty() {
            continue;
        }
        if cleaned.starts_with("[[") && cleaned.ends_with("]]") && cleaned.len() > 4 {
            let hdr = cleaned[2..cleaned.len() - 2].trim();
            let parts: Vec<String> = hdr.split('.').map(|x| x.trim().to_string()).collect();
            if parts.is_empty() {
                return Err(format!("Empty array-of-tables header at line {}", line_no + 1));
            }
            let parent = ensure_table_path(&mut root, &parts[..parts.len() - 1])?;
            let last = &parts[parts.len() - 1];
            if !parent.contains_key(last) {
                parent.insert(last.clone(), TomlVal::Arr(Vec::new()));
            }
            match parent.get_mut(last) {
                Some(TomlVal::Arr(arr)) => arr.push(TomlVal::Table(BTreeMap::new())),
                _ => return Err(format!("Type conflict on [[{}]]", hdr)),
            }
            current_path = parts;
            continue;
        }
        if cleaned.starts_with('[') && cleaned.ends_with(']') && cleaned.len() > 2 {
            let hdr = cleaned[1..cleaned.len() - 1].trim();
            let parts: Vec<String> = hdr.split('.').map(|x| x.trim().to_string()).collect();
            let _ = ensure_table_path(&mut root, &parts)?;
            current_path = parts;
            continue;
        }
        let eq_pos = cleaned
            .find('=')
            .ok_or_else(|| format!("Missing '=' in TOML at line {}", line_no + 1))?;
        let key = cleaned[..eq_pos].trim().to_string();
        let val_str = cleaned[eq_pos + 1..].trim();
        let val = parse_scalar_or_array(val_str)?;
        let target = ensure_table_path(&mut root, &current_path)?;
        if target.contains_key(&key) {
            return Err(format!("Duplicate TOML key '{}' at line {}", key, line_no + 1));
        }
        target.insert(key, val);
    }
    Ok(root)
}
