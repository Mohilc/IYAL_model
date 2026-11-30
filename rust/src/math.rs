//! Safe recursive-descent arithmetic evaluator (zero eval/code-injection).

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize(expr: &str) -> Result<Vec<Token>, String> {
    let normalized = expr.replace("**", "^");
    let chars: Vec<char> = normalized.chars().collect();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let v = s.parse::<f64>().map_err(|_| format!("Invalid number '{s}'"))?;
            toks.push(Token::Num(v));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            toks.push(Token::Ident(chars[start..i].iter().collect()));
            continue;
        }
        match ch {
            '+' => toks.push(Token::Plus),
            '-' => toks.push(Token::Minus),
            '*' => toks.push(Token::Star),
            '/' => toks.push(Token::Slash),
            '%' => toks.push(Token::Percent),
            '^' => toks.push(Token::Caret),
            '(' => toks.push(Token::LParen),
            ')' => toks.push(Token::RParen),
            ',' => toks.push(Token::Comma),
            _ => return Err(format!("Disallowed character '{ch}'")),
        }
        i += 1;
    }
    Ok(toks)
}

pub fn safe_eval_math(expr: &str) -> Result<f64, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() || trimmed.len() > 200 {
        return Err("Expression must be 1..=200 chars".into());
    }
    let toks = tokenize(trimmed)?;
    let mut p = MathParser { toks: &toks, pos: 0 };
    let val = p.parse_expr()?;
    if p.pos != toks.len() {
        return Err("Unexpected trailing tokens".into());
    }
    if !val.is_finite() {
        return Err("Non-finite math result".into());
    }
    Ok((val * 1e8).round() / 1e8)
}

struct MathParser<'a> {
    toks: &'a [Token],
    pos: usize,
}

impl<'a> MathParser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.toks.get(self.pos)
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                Token::Minus => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_power()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.pos += 1;
                    lhs *= self.parse_power()?;
                }
                Token::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("Division by zero".into());
                    }
                    lhs /= rhs;
                }
                Token::Percent => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("Modulo by zero".into());
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            let exp = self.parse_power()?;
            if exp.abs() > 1000.0 || base.abs() > 1e9 {
                return Err("Exponent or base exceeds safe limits".into());
            }
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Token::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("Missing ')'".into());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            match self.peek() {
                                Some(Token::Comma) => self.pos += 1,
                                Some(Token::RParen) => break,
                                _ => return Err("Expected ',' or ')'".into()),
                            }
                        }
                    }
                    self.pos += 1;
                    return call_safe_fn(&name, &args);
                }
                match name.as_str() {
                    "pi" => Ok(std::f64::consts::PI),
                    "e" => Ok(std::f64::consts::E),
                    _ => Err(format!("Unknown identifier '{name}'")),
                }
            }
            _ => Err("Expected number or expression".into()),
        }
    }
}

fn call_safe_fn(name: &str, args: &[f64]) -> Result<f64, String> {
    match (name, args) {
        ("abs", [x]) => Ok(x.abs()),
        ("sqrt", [x]) => Ok(x.sqrt()),
        ("sin", [x]) => Ok(x.sin()),
        ("cos", [x]) => Ok(x.cos()),
        ("tan", [x]) => Ok(x.tan()),
        ("log", [x]) => Ok(x.ln()),
        ("log10", [x]) => Ok(x.log10()),
        ("floor", [x]) => Ok(x.floor()),
        ("ceil", [x]) => Ok(x.ceil()),
        ("round", [x]) => Ok(x.round()),
        ("round", [x, p]) => {
            let factor = 10f64.powi(p.round() as i32);
            Ok((x * factor).round() / factor)
        }
        ("min", vals) if !vals.is_empty() => Ok(vals.iter().copied().fold(f64::INFINITY, f64::min)),
        ("max", vals) if !vals.is_empty() => Ok(vals.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        _ => Err(format!("Disallowed function '{name}' or arg count")),
    }
}
