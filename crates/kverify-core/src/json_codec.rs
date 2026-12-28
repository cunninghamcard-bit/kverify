#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Result<&[(String, JsonVal)], String> {
        match self {
            JsonVal::Obj(entries) => Ok(entries.as_slice()),
            _ => Err("Expected JSON object".to_string()),
        }
    }

    pub fn as_arr(&self) -> Result<&[JsonVal], String> {
        match self {
            JsonVal::Arr(items) => Ok(items.as_slice()),
            _ => Err("Expected JSON array".to_string()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            JsonVal::Str(s) => Ok(s.as_str()),
            _ => Err("Expected JSON string".to_string()),
        }
    }

    pub fn as_int(&self) -> Result<i64, String> {
        match self {
            JsonVal::Int(n) => Ok(*n),
            _ => Err("Expected JSON integer".to_string()),
        }
    }
}

pub fn obj_get<'a>(entries: &'a [(String, JsonVal)], key: &str) -> Option<&'a JsonVal> {
    for (k, v) in entries {
        if k == key {
            return Some(v);
        }
    }
    None
}

pub fn obj_req<'a>(
    entries: &'a [(String, JsonVal)],
    key: &str,
    ctx: &str,
) -> Result<&'a JsonVal, String> {
    obj_get(entries, key).ok_or_else(|| format!("Missing required field '{}' in {}", key, ctx))
}

pub fn obj_check_keys(
    entries: &[(String, JsonVal)],
    allowed: &[&str],
    ctx: &str,
) -> Result<(), String> {
    for (k, _) in entries {
        if !allowed.iter().any(|a| *a == k.as_str()) {
            return Err(format!("Unknown field '{}' in {}", k, ctx));
        }
    }
    Ok(())
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        if self.pos < self.bytes.len() {
            Some(self.bytes[self.pos])
        } else {
            None
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        let ch = self.peek().ok_or_else(|| "Unexpected EOF in JSON".to_string())?;
        match ch {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(format!("Unexpected JSON byte '{}' at {}", ch as char, self.pos)),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.pos + expected.len() > self.bytes.len()
            || &self.bytes[self.pos..self.pos + expected.len()] != expected
        {
            return Err(format!("Expected literal at {}", self.pos));
        }
        self.pos += expected.len();
        Ok(())
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
            return Err(format!("Expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("Unterminated escape in JSON string".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => out.push(esc as char),
                }
            } else {
                out.push(b as char);
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        let mut is_float = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() {
                self.pos += 1;
            } else if b == b'.' || b == b'e' || b == b'E' || b == b'+' || b == b'-' {
                is_float = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 number".to_string())?;
        if is_float {
            let fv = slice
                .parse::<f64>()
                .map_err(|_| format!("Invalid float '{}'", slice))?;
            Ok(JsonVal::Float(fv))
        } else {
            let iv = slice
                .parse::<i64>()
                .map_err(|_| format!("Invalid integer '{}'", slice))?;
            Ok(JsonVal::Int(iv))
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.expect_bytes(b"[")?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("Expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.expect_bytes(b"{")?;
        let mut entries: Vec<(String, JsonVal)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            let key = self.parse_str()?;
            self.expect_bytes(b":")?;
            let val = self.parse_val()?;
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(format!("Duplicate JSON key '{}'", key));
            }
            entries.push((key, val));
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err(format!("Expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

pub fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut cur = JsonCursor {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = cur.parse_val()?;
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err("Trailing characters after JSON root".to_string());
    }
    Ok(val)
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn to_json_pretty(val: &JsonVal, indent: usize) -> String {
    let pad = " ".repeat(indent);
    let inner_pad = " ".repeat(indent + 2);
    match val {
        JsonVal::Null => "null".to_string(),
        JsonVal::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        JsonVal::Int(i) => i.to_string(),
        JsonVal::Float(f) => format!("{:.3}", f),
        JsonVal::Str(s) => escape_json_str(s),
        JsonVal::Arr(items) => {
            if items.is_empty() {
                return "[]".to_string();
            }
            let parts: Vec<String> = items
                .iter()
                .map(|it| format!("{}{}", inner_pad, to_json_pretty(it, indent + 2)))
                .collect();
            format!("[\n{}\n{}]", parts.join(",\n"), pad)
        }
        JsonVal::Obj(entries) => {
            if entries.is_empty() {
                return "{}".to_string();
            }
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}{}: {}",
                        inner_pad,
                        escape_json_str(k),
                        to_json_pretty(v, indent + 2)
                    )
                })
                .collect();
            format!("{{\n{}\n{}}}", parts.join(",\n"), pad)
        }
    }
}
